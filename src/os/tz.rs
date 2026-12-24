//! Local time of a time zone id such as `America/New_York`.
//!
//! `tz.txt` holds the POSIX rule of every zone of the IANA database (public domain), i.e. the rule
//! in force today; it is applied to all times.

/// Broken-down local time, with the fields of C's `struct tm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Tm {
    pub sec: i32,
    pub min: i32,
    pub hour: i32,
    pub mday: i32,
    pub mon: i32,
    /// Years since 1900.
    pub year: i64,
    pub wday: i32,
    pub yday: i32,
}

/// Day `week` (5: the last one) of weekday `wday` in `month`, at `time` seconds local time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Rule {
    month: i64,
    week: i64,
    wday: i64,
    time: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Zone {
    /// Name and seconds east of UTC in standard time.
    pub std: (String, i64),
    /// The same in summer.
    pub dst: Option<(String, i64)>,
    rules: Option<(Rule, Rule)>,
}

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}

/// `gmtime`: `None` when the year does not fit.
pub fn civil(secs: i64) -> Option<Tm> {
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    let z = i128::from(days) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let mday = (doy - (153 * mp + 2) / 5 + 1) as i32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as i64;
    let year = yoe + era * 400 + i128::from(month <= 2);
    let year = i64::from(i32::try_from(year - 1900).ok()?);
    Some(Tm {
        sec: (rem % 60) as i32,
        min: (rem / 60 % 60) as i32,
        hour: (rem / 3600) as i32,
        mday,
        mon: month as i32 - 1,
        year,
        wday: (days + 4).rem_euclid(7) as i32,
        yday: (days - days_from_civil(year + 1900, 1, 1)) as i32,
    })
}

/// `timegm`: also takes fields out of their range.
pub fn seconds(tm: &Tm) -> i64 {
    let months = tm.year * 12 + i64::from(tm.mon);
    let (year, month) = (months.div_euclid(12) + 1900, months.rem_euclid(12) + 1);
    (days_from_civil(year, month, 1) + i64::from(tm.mday) - 1) * 86_400
        + i64::from(tm.hour) * 3600
        + i64::from(tm.min) * 60
        + i64::from(tm.sec)
}

impl Rule {
    /// Local time of the change in `year`, in seconds since 1970.
    fn at(&self, year: i64) -> i64 {
        let first = days_from_civil(year, self.month, 1);
        let next = if self.month == 12 { (year + 1, 1) } else { (year, self.month + 1) };
        let len = days_from_civil(next.0, next.1, 1) - first;
        let mut day = (self.wday - (first + 4)).rem_euclid(7) + (self.week - 1) * 7;
        if day >= len {
            day -= 7;
        }
        (first + day) * 86_400 + self.time
    }
}

impl Zone {
    /// The zone `id` (`GMT` when unknown, as in Java and bionic).
    pub fn named(id: &str) -> Self {
        include_str!("tz.txt")
            .lines()
            .filter_map(|l| l.split_once(' '))
            .find(|(_, ids)| ids.split(' ').any(|i| i == id))
            .and_then(|(rule, _)| Self::parse(rule))
            .unwrap_or(Self { std: ("GMT".into(), 0), dst: None, rules: None })
    }

    /// Parses `std offset [dst [offset] , rule , rule]`.
    fn parse(s: &str) -> Option<Self> {
        fn name(s: &str) -> Option<(String, &str)> {
            if let Some(rest) = s.strip_prefix('<') {
                let (n, rest) = rest.split_once('>')?;
                return Some((n.into(), rest));
            }
            let end = s.find(|c: char| !c.is_ascii_alphabetic()).unwrap_or(s.len());
            (end > 0).then(|| (s[..end].into(), &s[end..]))
        }
        fn time(s: &str) -> Option<i64> {
            let (neg, digits) = match s.strip_prefix('-') {
                Some(d) => (true, d),
                None => (false, s.trim_start_matches('+')),
            };
            let mut secs = 0;
            for (part, unit) in digits.split(':').zip([3600, 60, 1]) {
                secs += part.parse::<i64>().ok()? * unit;
            }
            Some(if neg { -secs } else { secs })
        }
        fn rule(s: &str) -> Option<Rule> {
            let (day, at) = s.split_once('/').unwrap_or((s, "2"));
            let mut n = day.strip_prefix('M')?.split('.').map(|v| v.parse().ok());
            Some(Rule { month: n.next()??, week: n.next()??, wday: n.next()??, time: time(at)? })
        }
        let mut parts = s.split(',');
        let (std, rest) = name(parts.next()?)?;
        let end = rest.find(|c: char| c == '<' || c.is_ascii_alphabetic()).unwrap_or(rest.len());
        let std_off = -time(&rest[..end])?;
        let mut zone = Self { std: (std, std_off), dst: None, rules: None };
        if end < rest.len() {
            let (dst, off) = name(&rest[end..])?;
            let off = if off.is_empty() { std_off + 3600 } else { -time(off)? };
            zone.dst = Some((dst, off));
            zone.rules = Some((rule(parts.next()?)?, rule(parts.next()?)?));
        }
        Some(zone)
    }

    /// `(name, seconds east of UTC, whether it is summer time)` at `utc`.
    pub fn at(&self, utc: i64) -> (&str, i64, bool) {
        if let (Some((name, off)), Some((start, end))) = (&self.dst, &self.rules) {
            let year = civil(utc.saturating_add(self.std.1)).map_or(1970, |t| t.year + 1900);
            let (start, end) = (start.at(year) - self.std.1, end.at(year) - off);
            let summer =
                if start < end { (start..end).contains(&utc) } else { !(end..start).contains(&utc) };
            if summer {
                return (name, *off, true);
            }
        }
        (&self.std.0, self.std.1, false)
    }

    /// `mktime`: the time whose local fields are `tm`. `is_dst` picks one where two fit.
    pub fn to_utc(&self, tm: &Tm, is_dst: i32) -> i64 {
        let local = seconds(tm);
        let dst = self.dst.as_ref().map_or(self.std.1, |d| d.1);
        let order = if is_dst > 0 { [dst, self.std.1] } else { [self.std.1, dst] };
        let fits = |off: &&i64| self.at(local - **off).1 == **off;
        local - order.iter().find(fits).unwrap_or(&self.std.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zones_change_with_the_season() {
        let ny = Zone::named("America/New_York");
        assert_eq!(ny.at(1_735_689_600), ("EST", -18_000, false));
        assert_eq!(ny.at(1_720_000_000), ("EDT", -14_400, true));
        assert_eq!(Zone::named("Australia/Sydney").at(1_735_689_600).0, "AEDT");
        assert_eq!(Zone::named("Asia/Shanghai").at(0), ("CST", 28_800, false));
        for t in [1_735_689_600, 1_720_000_000] {
            let tm = civil(t + ny.at(t).1).unwrap();
            assert_eq!(ny.to_utc(&tm, -1), t);
        }
        assert_eq!(civil(951_782_400).map(|t| (t.year, t.mon, t.mday, t.yday)), Some((100, 1, 29, 59)));
    }
}
