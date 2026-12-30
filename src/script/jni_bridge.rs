use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ptr::NonNull;
use std::rc::Rc;

use rquickjs::function::Args;
use rquickjs::qjs::JSContext;
use rquickjs::{Ctx, Function, Object, Persistent, TypedArray, Value};

use crate::crash::BreadcrumbRing;
use crate::diag::EnvDiag;
use crate::jni::handler::{
    default_call_object_method, default_call_static_object_method, is_local_static,
    try_default_call_boolean_method, try_default_call_char_method, try_default_call_int_method,
    try_default_call_long_method, try_default_call_static_boolean_method,
    try_default_call_static_long_method, try_default_call_static_void_method,
    try_default_call_void_method,
};
use crate::jni::{
    FieldDesc, JObjectRef, JValue, JniContext, JniHandler, MethodDesc, ObjectTable,
};

thread_local! {
    pub(crate) static CURRENT_JS_CTX: Cell<Option<NonNull<JSContext>>> = const { Cell::new(None) };
    static ACTIVE_OBJECTS: Cell<Option<NonNull<ObjectTable>>> = const { Cell::new(None) };
    /// 进入 JS JNI 回调前的 `ObjectTable.next_handle()` 水位，用于区分“返回既有句柄”与“回调内新建句柄”
    static HOOK_PRE_NEXT_HANDLE: Cell<u64> = const { Cell::new(0) };
    /// 开启后，`JsJniHandler` 不在 `ScriptHost` 借用期内直接执行 JS，而是捕获为 `DeferredJsCall` 交由外层可重入循环执行
    static DEFER_JS_MODE: Cell<bool> = const { Cell::new(false) };
    static DEFERRED_JS_CALL: RefCell<Option<DeferredJsCall>> = const { RefCell::new(None) };
    /// The host was asked first and declined, so it is not asked again while the built-in model
    /// answers.
    static HOST_DECLINED: Cell<bool> = const { Cell::new(false) };
}

/// 延迟 JNI JS 回调的归属返回类型（根据 `JNIEnv` 跳板槽位精确映射）
#[derive(Debug, Clone)]
pub(crate) enum DeferredJniReturn {
    Object { ret_char_array: bool },
    NewObject { class_name: String },
    Boolean,
    Byte,
    Char,
    Short,
    Int,
    Long,
    Float,
    Double,
    Void,
}

impl DeferredJniReturn {
    pub(crate) fn from_slot(slot_addr: u64, class_name: &str, sig: &str) -> Self {
        use crate::jni::env::{ENV_TRAMPOLINE_SLOT_OFFSET, JNI_TRAMPOLINE_BASE};
        let raw_slot = ((slot_addr.saturating_sub(JNI_TRAMPOLINE_BASE)) / 4) as usize;
        let env_slot = raw_slot.saturating_sub(ENV_TRAMPOLINE_SLOT_OFFSET);
        let ret_char_array =
            (sig.starts_with('(') && sig.ends_with(")[C")) || sig == "[C";
        match env_slot {
            10 => Self::Object { ret_char_array: false },
            11 | 32 => Self::Boolean,
            28..=30 => Self::NewObject {
                class_name: class_name.to_string(),
            },
            34..=36 | 64..=66 | 114..=116 | 95 | 145 => Self::Object { ret_char_array },
            37..=39 | 67..=69 | 117..=119 | 96 | 146 => Self::Boolean,
            40..=42 | 70..=72 | 120..=122 | 97 | 147 => Self::Byte,
            43..=45 | 73..=75 | 123..=125 | 98 | 148 => Self::Char,
            46..=48 | 76..=78 | 126..=128 | 99 | 149 => Self::Short,
            49..=51 | 79..=81 | 129..=131 | 100 | 150 => Self::Int,
            52..=54 | 82..=84 | 132..=134 | 101 | 151 => Self::Long,
            55..=57 | 85..=87 | 135..=137 | 102 | 152 => Self::Float,
            58..=60 | 88..=90 | 138..=140 | 103 | 153 => Self::Double,
            _ => Self::Void,
        }
    }
}

/// 脱离 `ObjectTable` 借用的参数快照（用于延迟至释放 `ScriptHost` 后再构造 JS 参数）
#[derive(Debug, Clone)]
pub(crate) enum DeferredJsArg {
    Void,
    Boolean(bool),
    Byte(i8),
    Char(u16),
    Short(i16),
    Int(i32),
    Long(i64),
    Float(f32),
    Double(f64),
    Null,
    String(String),
    ObjRef(u64),
}

impl DeferredJsArg {
    fn from_jvalue(v: &JValue, objects: &ObjectTable) -> Self {
        match *v {
            JValue::Void => Self::Void,
            JValue::Boolean(b) => Self::Boolean(b),
            JValue::Byte(b) => Self::Byte(b),
            JValue::Char(c) => Self::Char(c),
            JValue::Short(s) => Self::Short(s),
            JValue::Int(i) => Self::Int(i),
            JValue::Long(l) => Self::Long(l),
            JValue::Float(f) => Self::Float(f),
            JValue::Double(d) => Self::Double(d),
            JValue::Object(r) => {
                if r.is_null() {
                    Self::Null
                } else if let Some(s) = objects.get_string(r) {
                    Self::String(s.to_string())
                } else {
                    Self::ObjRef(r.0)
                }
            }
        }
    }

    fn to_js<'js>(&self, ctx: &Ctx<'js>) -> rquickjs::Result<Value<'js>> {
        match self {
            Self::Void => Ok(Value::new_undefined(ctx.clone())),
            Self::Boolean(b) => Ok(Value::new_bool(ctx.clone(), *b)),
            Self::Byte(v) => Ok(Value::new_int(ctx.clone(), i32::from(*v))),
            Self::Char(v) => Ok(Value::new_int(ctx.clone(), i32::from(*v))),
            Self::Short(v) => Ok(Value::new_int(ctx.clone(), i32::from(*v))),
            Self::Int(v) => Ok(Value::new_int(ctx.clone(), *v)),
            Self::Long(v) => Ok(Value::new_number(ctx.clone(), *v as f64)),
            Self::Float(v) => Ok(Value::new_float(ctx.clone(), f64::from(*v))),
            Self::Double(v) => Ok(Value::new_float(ctx.clone(), *v)),
            Self::Null => Ok(Value::new_null(ctx.clone())),
            Self::String(s) => Ok(rquickjs::String::from_str(ctx.clone(), s)?.into_value()),
            Self::ObjRef(r) => Ok(Value::new_number(ctx.clone(), *r as f64)),
        }
    }
}

pub(crate) enum DeferredJsTarget {
    Hook {
        hook_id: u64,
        func: Persistent<Function<'static>>,
        norm_cls: String,
        decl_cls: String,
        name: String,
        sig: String,
        is_static: bool,
        this_obj: Option<JObjectRef>,
        args: Vec<DeferredJsArg>,
    },
    Unhandled {
        func: Persistent<Function<'static>>,
        kind: String,
        norm_cls: String,
        this_obj: Option<JObjectRef>,
        name: String,
        sig: String,
        is_static: bool,
        args: Vec<DeferredJsArg>,
        /// Asked before the built-in model, which answers when the callback does not.
        first: bool,
    },
}

pub(crate) struct DeferredJsCall {
    pub target: DeferredJsTarget,
    pub pre_next_handle: u64,
}

/// Runs `f` with the host left out: see [`HOST_DECLINED`].
pub(crate) fn with_host_declined<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            HOST_DECLINED.with(|c| c.set(self.0));
        }
    }
    let _reset = Reset(HOST_DECLINED.with(|c| c.replace(true)));
    f()
}

/// 在延迟捕获模式下执行一段 JNI 槽位分发（仅捕获待调 JS，不立即调用 QuickJS），返回捕获到的延迟调用
pub(crate) fn with_defer_js_capture<R>(f: impl FnOnce() -> R) -> (R, Option<DeferredJsCall>) {
    struct ResetGuard(bool, Option<DeferredJsCall>);
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            DEFER_JS_MODE.with(|c| c.set(self.0));
            if let Some(prev) = self.1.take() {
                DEFERRED_JS_CALL.with(|c| *c.borrow_mut() = Some(prev));
            }
        }
    }
    let prev_mode = DEFER_JS_MODE.with(|c| c.replace(true));
    let prev_call = DEFERRED_JS_CALL.with(|c| c.borrow_mut().take());
    let _guard = ResetGuard(prev_mode, prev_call);
    let out = f();
    let captured = DEFERRED_JS_CALL.with(|c| c.borrow_mut().take());
    (out, captured)
}

/// 在 `ScriptHost` 已释放借用且 Unicorn 停机状态下执行捕获到的 JS JNI 回调（支持任意深度的可重入 `emu.call` / `emu.load`）
pub(crate) fn execute_deferred_js_call<'js>(
    js_ctx: &Ctx<'js>,
    call: &DeferredJsCall,
) -> Option<Value<'js>> {
    match &call.target {
        DeferredJsTarget::Hook {
            hook_id,
            func: pfn,
            norm_cls,
            decl_cls,
            name,
            sig,
            is_static,
            this_obj,
            args,
        } => {
            if let Ok(func) = pfn.clone().restore(js_ctx) {
                let mut call_args =
                    Args::new(js_ctx.clone(), args.len() + usize::from(this_obj.is_some()));
                if let Ok(this_meta) = Object::new(js_ctx.clone()) {
                    let _ = this_meta.set("ref", this_obj.map(|r| r.0 as f64).unwrap_or(0.0));
                    let _ = this_meta.set("className", norm_cls.as_str());
                    let _ = this_meta.set("declaringClass", decl_cls.as_str());
                    let _ = this_meta.set("name", name.as_str());
                    let _ = this_meta.set("sig", sig.as_str());
                    let _ = this_meta.set("isStatic", *is_static);
                    let _ = this_meta.set("hookId", *hook_id as f64);
                    let _ = call_args.this(this_meta);
                }
                if let Some(obj) = this_obj {
                    let _ = call_args.push_arg(obj.0 as f64);
                }
                for a in args {
                    if let Ok(v) = a.to_js(js_ctx) {
                        let _ = call_args.push_arg(v);
                    }
                }
                match func.call_arg::<Value<'js>>(call_args) {
                    Ok(ret) => return Some(ret),
                    Err(err) => {
                        let detail = crate::script::hooks::format_js_error(js_ctx, err);
                        tracing::error!(
                            target: "runidbg::jni",
                            class = %norm_cls,
                            method = %name,
                            sig = %sig,
                            error = %detail,
                            "JS JNI 回调异常"
                        );
                        eprintln!("[JS JNI HOOK ERROR] {norm_cls}.{name}{sig}: {detail}");
                    }
                }
            }
            None
        }
        DeferredJsTarget::Unhandled {
            func: pfn,
            kind,
            norm_cls,
            this_obj,
            name,
            sig,
            is_static,
            args,
            first: _,
        } => {
            if let Ok(func) = pfn.clone().restore(js_ctx) {
                if let Ok(info) = Object::new(js_ctx.clone()) {
                    let _ = info.set("kind", kind.as_str());
                    let _ = info.set("className", norm_cls.as_str());
                    let _ = info.set("thisObj", this_obj.map(|r| r.0 as f64).unwrap_or(0.0));
                    let _ = info.set("name", name.as_str());
                    let _ = info.set("sig", sig.as_str());
                    let _ = info.set("isStatic", *is_static);
                    if let Ok(js_args) = rquickjs::Array::new(js_ctx.clone()) {
                        for (i, a) in args.iter().enumerate() {
                            if let Ok(v) = a.to_js(js_ctx) {
                                let _ = js_args.set(i, v);
                            }
                        }
                        let _ = info.set("args", js_args);
                    }
                    match func.call::<_, Value<'js>>((info,)) {
                        Ok(ret) => {
                            if !ret.is_undefined() {
                                return Some(ret);
                            }
                        }
                        Err(err) => {
                            let detail = crate::script::hooks::format_js_error(js_ctx, err);
                            tracing::error!(
                                target: "runidbg::jni",
                                kind = %kind,
                                class = %norm_cls,
                                method = %name,
                                sig = %sig,
                                error = %detail,
                                "JS JNI onUnhandled 回调异常"
                            );
                            eprintln!(
                                "[JS JNI onUnhandled ERROR] {kind} {norm_cls}.{name}{sig}: {detail}"
                            );
                        }
                    }
                }
            }
            None
        }
    }
}

/// 将 `execute_deferred_js_call` 的 JS 返回值按目标 `DeferredJniReturn` 转换为 `(x0, optional_fp)`
/// 其中 `optional_fp` 为 `Some((is_double, bits))`（写入 `D0` 或 `S0`）。
pub(crate) fn convert_deferred_js_result<'js>(
    js_ret: Option<Value<'js>>,
    ret_kind: &DeferredJniReturn,
    objects: &mut ObjectTable,
    pre_next_handle: u64,
) -> (u64, Option<(bool, u64)>) {
    let prev_next = HOOK_PRE_NEXT_HANDLE.with(|c| c.replace(pre_next_handle));
    let out = match (ret_kind, js_ret) {
        (DeferredJniReturn::Void, _) => (0, None),
        (DeferredJniReturn::NewObject { class_name }, None) => {
            let r = objects.add_local(crate::jni::JObject::Custom {
                class_name: class_name.clone(),
                fields: Default::default(),
            });
            (r.0, None)
        }
        (DeferredJniReturn::NewObject { .. }, Some(v)) => (js_to_jobject(v, objects).0, None),
        (DeferredJniReturn::Object { .. }, None) => (0, None),
        (DeferredJniReturn::Object { ret_char_array }, Some(v)) => {
            if *ret_char_array {
                if let Some(s) = v.as_string() {
                    if let Ok(rust_s) = s.to_string() {
                        let r = objects.add_char_array(rust_s.encode_utf16().collect::<Vec<u16>>());
                        HOOK_PRE_NEXT_HANDLE.with(|c| c.set(prev_next));
                        return (r.0, None);
                    }
                }
            }
            (js_to_jobject(v, objects).0, None)
        }
        (DeferredJniReturn::Boolean, Some(v)) => (u64::from(js_to_bool(&v)), None),
        (DeferredJniReturn::Byte, Some(v)) => ((js_to_i64(&v) as i8) as i64 as u64, None),
        (DeferredJniReturn::Char, Some(v)) => (u64::from(js_to_i64(&v) as u16), None),
        (DeferredJniReturn::Short, Some(v)) => ((js_to_i64(&v) as i16) as i64 as u64, None),
        (DeferredJniReturn::Int, Some(v)) => ((js_to_i64(&v) as i32) as i64 as u64, None),
        (DeferredJniReturn::Long, Some(v)) => (js_to_i64(&v) as u64, None),
        (DeferredJniReturn::Float, Some(v)) => {
            let bits = u64::from((js_to_f64(&v) as f32).to_bits());
            (bits, Some((false, bits)))
        }
        (DeferredJniReturn::Double, Some(v)) => {
            let bits = js_to_f64(&v).to_bits();
            (bits, Some((true, bits)))
        }
        (DeferredJniReturn::Float, None) => (0, Some((false, 0))),
        (DeferredJniReturn::Double, None) => (0, Some((true, 0))),
        (_, None) => (0, None),
    };
    HOOK_PRE_NEXT_HANDLE.with(|c| c.set(prev_next));
    out
}

/// RAII 守卫：在 Rust 调入 Unicorn 执行期间暴露当前线程的 QuickJS `JSContext`
pub(crate) struct JsCtxGuard {
    prev: Option<NonNull<JSContext>>,
}

impl JsCtxGuard {
    pub fn enter(ctx: &Ctx<'_>) -> Self {
        let prev = CURRENT_JS_CTX.with(|cell| cell.replace(Some(ctx.as_raw())));
        Self { prev }
    }
}

impl Drop for JsCtxGuard {
    fn drop(&mut self) {
        CURRENT_JS_CTX.with(|cell| cell.set(self.prev));
    }
}

/// 获取当前线程活跃的 QuickJS 上下文指针
pub(crate) fn current_js_ctx() -> Option<NonNull<JSContext>> {
    CURRENT_JS_CTX.with(Cell::get)
}

/// RAII 守卫：在 JS JNI 回调执行期间暴露当前活跃的 `ObjectTable`，避免 `ScriptHost` 重入借用冲突
struct ActiveObjectsGuard {
    prev: Option<NonNull<ObjectTable>>,
    prev_next_handle: u64,
}

impl ActiveObjectsGuard {
    fn enter(objects: &mut ObjectTable) -> Self {
        let pre_next = objects.next_handle();
        let ptr = NonNull::from(objects);
        let prev = ACTIVE_OBJECTS.with(|cell| cell.replace(Some(ptr)));
        let prev_next_handle = HOOK_PRE_NEXT_HANDLE.with(|cell| cell.replace(pre_next));
        Self {
            prev,
            prev_next_handle,
        }
    }
}

impl Drop for ActiveObjectsGuard {
    fn drop(&mut self) {
        ACTIVE_OBJECTS.with(|cell| cell.set(self.prev));
        HOOK_PRE_NEXT_HANDLE.with(|cell| cell.set(self.prev_next_handle));
    }
}

/// 若当前正处于 JS JNI 回调或 Unicorn 原生 Hook 回调内部，直接借用活跃 `ObjectTable` 执行闭包
pub(crate) fn with_active_objects<R>(f: impl FnOnce(&mut ObjectTable) -> R) -> Option<R> {
    if let Some(mut ptr) = ACTIVE_OBJECTS.with(Cell::get) {
        // SAFETY: `ActiveObjectsGuard` 保证在单线程同步回调期间指针有效且无别名可变引用
        let obj_ref = unsafe { ptr.as_mut() };
        return Some(f(obj_ref));
    }
    crate::script::hooks::with_active_uc(|uc| f(&mut uc.get_data_mut().jni.objects))
}

/// `list_hooks()` 返回的已注册 Hook 摘要
pub(crate) struct RegisteredHookInfo {
    pub id: u64,
    pub kind: &'static str,
    pub class_name: String,
    pub name: String,
    pub sig: Option<String>,
    pub hits: u64,
}

/// 单条已注册 JS JNI Hook 元数据（携带唯一 ID 与命中计数）
pub(crate) struct HookEntry {
    pub id: u64,
    pub func: Persistent<Function<'static>>,
    pub hits: Cell<u64>,
}

/// 存储每个模拟器实例注册的 JS JNI 回调表
///
/// 按 `field_hooks`（字段专属）、`method_hooks`（方法专属，支持精确签名重载）与
/// `hooks`（历史兼容的按名通用表）分表存储，彻底消除同名字段与方法互相劫持。
#[derive(Default)]
pub(crate) struct JsHookTable {
    pub hooks: HashMap<(String, String), HookEntry>,
    pub field_hooks: HashMap<(String, String, Option<String>), HookEntry>,
    pub method_hooks: HashMap<(String, String, Option<String>), HookEntry>,
    next_hook_id: u64,
    pub unhandled: Option<Persistent<Function<'static>>>,
    /// `unhandled` also comes before the built-in models of state: `onUnhandled(fn, { first })`.
    pub host_first: bool,
    pub diag: EnvDiag,
    pub breadcrumbs: BreadcrumbRing,
}

impl JsHookTable {
    fn alloc_entry(&mut self, func: Persistent<Function<'static>>) -> HookEntry {
        self.next_hook_id += 1;
        HookEntry {
            id: self.next_hook_id,
            func,
            hits: Cell::new(0),
        }
    }

    /// 智能注册：
    /// - 含 `(`（如 `"g()Lcas/c0;"`）→ 方法专属 + 精确签名；
    /// - 含 `:`（如 `"g:[C"` 或 `"field:g"`）→ 字段专属（可选签名）；
    /// - 纯名称（如 `"getValue"`）→ 兼容旧版通用表。
    pub fn insert_hook(
        &mut self,
        class_name: &str,
        key: &str,
        func: Persistent<Function<'static>>,
    ) {
        if key.contains('(') {
            self.insert_method_hook(class_name, key, func);
        } else if let Some(rest) = key.strip_prefix("field:") {
            self.insert_field_hook(class_name, rest, func);
        } else if key.contains(':') {
            self.insert_field_hook(class_name, key, func);
        } else {
            let norm = class_name.replace('.', "/");
            let entry = self.alloc_entry(func);
            self.hooks.insert((norm, key.to_string()), entry);
        }
    }

    /// 显式注册字段 Hook（支持 `"name"` 或 `"name:sig"`，绝不劫持同名方法）
    pub fn insert_field_hook(
        &mut self,
        class_name: &str,
        key: &str,
        func: Persistent<Function<'static>>,
    ) {
        let norm = class_name.replace('.', "/");
        let (name, sig) = match key.split_once(':') {
            Some((n, s)) if !s.is_empty() => (n.to_string(), Some(s.to_string())),
            _ => (key.to_string(), None),
        };
        let entry = self.alloc_entry(func);
        self.field_hooks.insert((norm, name, sig), entry);
    }

    /// 显式注册方法 Hook（支持 `"name"` 或 `"name(args)ret"` 精确重载签名，绝不劫持同名字段）
    pub fn insert_method_hook(
        &mut self,
        class_name: &str,
        key: &str,
        func: Persistent<Function<'static>>,
    ) {
        let norm = class_name.replace('.', "/");
        let (name, sig) = match key.find('(') {
            Some(idx) => (key[..idx].to_string(), Some(key[idx..].to_string())),
            None => (key.to_string(), None),
        };
        let entry = self.alloc_entry(func);
        self.method_hooks.insert((norm, name, sig), entry);
    }

    /// 查找字段或方法 Hook（按 精确签名 > 同类无签名 > 声明类精确签名 > 声明类无签名 > 旧版通用表）
    /// 命中时自动累加命中计数并返回 `(hook_id, func)`
    pub fn lookup(
        &self,
        norm_cls: &str,
        decl_cls: &str,
        name: &str,
        sig: &str,
        is_field: bool,
    ) -> Option<(u64, Persistent<Function<'static>>)> {
        let hit = |entry: &HookEntry| -> (u64, Persistent<Function<'static>>) {
            entry.hits.set(entry.hits.get() + 1);
            (entry.id, entry.func.clone())
        };
        let typed_map = if is_field {
            &self.field_hooks
        } else {
            &self.method_hooks
        };
        let sig_opt = (!sig.is_empty()).then(|| sig.to_string());
        if let Some(ref s) = sig_opt {
            if let Some(e) = typed_map.get(&(norm_cls.to_string(), name.to_string(), Some(s.clone()))) {
                return Some(hit(e));
            }
        }
        if let Some(e) = typed_map.get(&(norm_cls.to_string(), name.to_string(), None)) {
            return Some(hit(e));
        }
        if decl_cls != norm_cls {
            if let Some(ref s) = sig_opt {
                if let Some(e) = typed_map.get(&(decl_cls.to_string(), name.to_string(), Some(s.clone()))) {
                    return Some(hit(e));
                }
            }
            if let Some(e) = typed_map.get(&(decl_cls.to_string(), name.to_string(), None)) {
                return Some(hit(e));
            }
        }
        if let Some(e) = self.hooks.get(&(norm_cls.to_string(), name.to_string())) {
            return Some(hit(e));
        }
        if decl_cls != norm_cls {
            if let Some(e) = self.hooks.get(&(decl_cls.to_string(), name.to_string())) {
                return Some(hit(e));
            }
        }
        None
    }

    /// Whether a hook names exactly this method.
    pub fn has_exact(&self, cls: &str, name: &str, sig: &str) -> bool {
        self.method_hooks
            .contains_key(&(cls.to_string(), name.to_string(), Some(sig.to_string())))
    }

    /// 枚举全部已注册 Hook（按 ID 升序）
    pub fn list_hooks(&self) -> Vec<RegisteredHookInfo> {
        let mut out = Vec::with_capacity(
            self.field_hooks.len() + self.method_hooks.len() + self.hooks.len(),
        );
        for ((cls, name, sig), e) in &self.field_hooks {
            out.push(RegisteredHookInfo {
                id: e.id,
                kind: "field",
                class_name: cls.clone(),
                name: name.clone(),
                sig: sig.clone(),
                hits: e.hits.get(),
            });
        }
        for ((cls, name, sig), e) in &self.method_hooks {
            out.push(RegisteredHookInfo {
                id: e.id,
                kind: "method",
                class_name: cls.clone(),
                name: name.clone(),
                sig: sig.clone(),
                hits: e.hits.get(),
            });
        }
        for ((cls, name), e) in &self.hooks {
            out.push(RegisteredHookInfo {
                id: e.id,
                kind: "any",
                class_name: cls.clone(),
                name: name.clone(),
                sig: None,
                hits: e.hits.get(),
            });
        }
        out.sort_by_key(|item| item.id);
        out
    }

    pub fn clear_all(&mut self) {
        self.hooks.clear();
        self.field_hooks.clear();
        self.method_hooks.clear();
        self.unhandled = None;
        self.host_first = false;
    }

    pub fn set_unhandled(&mut self, func: Persistent<Function<'static>>, host_first: bool) {
        self.unhandled = Some(func);
        self.host_first = host_first;
    }
}

/// 将 `JniHandler` 回调桥接到 QuickJS 函数
pub(crate) struct JsJniHandler {
    table: Rc<RefCell<JsHookTable>>,
}

impl JsJniHandler {
    pub fn new(table: Rc<RefCell<JsHookTable>>) -> Self {
        Self { table }
    }

    fn invoke_hook<'js>(
        &self,
        ctx_jni: &mut JniContext<'_>,
        class_name: &str,
        obj: Option<JObjectRef>,
        method: &MethodDesc,
        args: &[JValue],
        f: impl FnOnce(&Ctx<'js>, Value<'js>, &mut ObjectTable),
    ) -> bool {
        let Some(raw_ctx) = CURRENT_JS_CTX.with(Cell::get) else {
            crate::jni::env::set_last_jni_hook_id(None);
            return false;
        };
        let norm_cls = class_name.replace('.', "/");
        let decl_cls = method.class_name.replace('.', "/");
        let is_field = !method.sig.starts_with('(');
        let hook_match = self
            .table
            .borrow()
            .lookup(&norm_cls, &decl_cls, &method.name, &method.sig, is_field);
        let Some((hook_id, pfn)) = hook_match else {
            crate::jni::env::set_last_jni_hook_id(None);
            return false;
        };

        if DEFER_JS_MODE.with(Cell::get) {
            if DEFERRED_JS_CALL.with(|c| c.borrow().is_some()) {
                return true;
            }
            let snap_args = args
                .iter()
                .map(|a| DeferredJsArg::from_jvalue(a, ctx_jni.objects))
                .collect();
            let call = DeferredJsCall {
                target: DeferredJsTarget::Hook {
                    hook_id,
                    func: pfn,
                    norm_cls,
                    decl_cls,
                    name: method.name.clone(),
                    sig: method.sig.clone(),
                    is_static: method.is_static,
                    this_obj: obj,
                    args: snap_args,
                },
                pre_next_handle: ctx_jni.objects.next_handle(),
            };
            DEFERRED_JS_CALL.with(|c| *c.borrow_mut() = Some(call));
            crate::jni::env::set_last_jni_hook_id(Some(hook_id));
            return true;
        }

        // SAFETY: `JsCtxGuard` 保证 `raw_ctx` 指向当前线程存活的 QuickJS 上下文
        let js_ctx: Ctx<'js> = unsafe { Ctx::from_raw(raw_ctx) };
        let _obj_guard = ActiveObjectsGuard::enter(ctx_jni.objects);

        if let Ok(func) = pfn.restore(&js_ctx) {
            let mut call_args = Args::new(js_ctx.clone(), args.len() + usize::from(obj.is_some()));
            if let Ok(this_meta) = Object::new(js_ctx.clone()) {
                let _ = this_meta.set("ref", obj.map(|r| r.0 as f64).unwrap_or(0.0));
                let _ = this_meta.set("className", norm_cls.as_str());
                let _ = this_meta.set("declaringClass", decl_cls.as_str());
                let _ = this_meta.set("name", method.name.as_str());
                let _ = this_meta.set("sig", method.sig.as_str());
                let _ = this_meta.set("isStatic", method.is_static);
                let _ = this_meta.set("hookId", hook_id as f64);
                let _ = call_args.this(this_meta);
            }
            if let Some(this_obj) = obj {
                let _ = call_args.push_arg(this_obj.0 as f64);
            }
            for a in args {
                if let Ok(v) = jvalue_to_js(&js_ctx, a, ctx_jni.objects) {
                    let _ = call_args.push_arg(v);
                }
            }
            match func.call_arg::<Value<'js>>(call_args) {
                Ok(ret) => {
                    f(&js_ctx, ret, ctx_jni.objects);
                    crate::jni::env::set_last_jni_hook_id(Some(hook_id));
                    return true;
                }
                Err(err) => {
                    let detail = crate::script::hooks::format_js_error(&js_ctx, err);
                    tracing::error!(
                        target: "runidbg::jni",
                        class = %norm_cls,
                        method = %method.name,
                        sig = %method.sig,
                        error = %detail,
                        "JS JNI 回调异常"
                    );
                    eprintln!(
                        "[JS JNI HOOK ERROR] {norm_cls}.{}{}: {detail}",
                        method.name, method.sig
                    );
                    crate::jni::env::set_last_jni_hook_id(Some(hook_id));
                    return true;
                }
            }
        }
        crate::jni::env::set_last_jni_hook_id(None);
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_unhandled<'js>(
        &self,
        ctx_jni: &mut JniContext<'_>,
        kind: &str,
        class_name: &str,
        obj: Option<JObjectRef>,
        method: &MethodDesc,
        args: &[JValue],
        f: impl FnOnce(&Ctx<'js>, Value<'js>, &mut ObjectTable),
    ) -> bool {
        let norm_cls = class_name.replace('.', "/");
        let sig_desc = format!("{norm_cls}.{}{}", method.name, method.sig);
        {
            let tbl = self.table.borrow();
            tbl.diag.record_missing_jni(&sig_desc);
            tbl.breadcrumbs.push(format!("[JNI {kind}] {sig_desc}"));
        }
        if HOST_DECLINED.with(Cell::get) {
            return false;
        }
        self.call_unhandled(ctx_jni, kind, norm_cls, obj, method, args, false, f)
    }

    /// Asks the host for a constructor or static member before the built-in model does, when the
    /// script wants that (`onUnhandled(fn, { first: true })`). `None`: not asked. `Some(false)`:
    /// asked, and the callback returned `undefined`.
    #[allow(clippy::too_many_arguments)]
    fn ask_host_first<'js>(
        &self,
        ctx_jni: &mut JniContext<'_>,
        kind: &str,
        class_name: &str,
        obj: Option<JObjectRef>,
        method: &MethodDesc,
        args: &[JValue],
        f: impl FnOnce(&Ctx<'js>, Value<'js>, &mut ObjectTable),
    ) -> Option<bool> {
        let is_hierarchy = matches!(kind, "GetSuperclass" | "IsAssignableFrom" | "IsInstanceOf");
        if !self.table.borrow().host_first
            || HOST_DECLINED.with(Cell::get)
            || (kind.starts_with("CallStatic") && is_local_static(class_name, &method.name))
        {
            return None;
        }
        // A built-in object among the arguments means nothing to the host.
        if !is_hierarchy {
            let holds_modelled = args.iter().filter_map(JValue::as_object).any(|r| {
                ctx_jni
                    .objects
                    .get(r)
                    .is_some_and(crate::jni::JObject::is_modelled)
            });
            if holds_modelled {
                return None;
            }
        }
        let norm_cls = class_name.replace('.', "/");
        Some(self.call_unhandled(ctx_jni, kind, norm_cls, obj, method, args, true, f))
    }

    #[allow(clippy::too_many_arguments)]
    fn call_unhandled<'js>(
        &self,
        ctx_jni: &mut JniContext<'_>,
        kind: &str,
        norm_cls: String,
        obj: Option<JObjectRef>,
        method: &MethodDesc,
        args: &[JValue],
        first: bool,
        f: impl FnOnce(&Ctx<'js>, Value<'js>, &mut ObjectTable),
    ) -> bool {
        let Some(raw_ctx) = CURRENT_JS_CTX.with(Cell::get) else {
            return false;
        };
        let Some(pfn) = self.table.borrow().unhandled.clone() else {
            return false;
        };

        if DEFER_JS_MODE.with(Cell::get) {
            if DEFERRED_JS_CALL.with(|c| c.borrow().is_some()) {
                return false;
            }
            let snap_args = args
                .iter()
                .map(|a| DeferredJsArg::from_jvalue(a, ctx_jni.objects))
                .collect();
            let call = DeferredJsCall {
                target: DeferredJsTarget::Unhandled {
                    func: pfn,
                    kind: kind.to_string(),
                    norm_cls,
                    this_obj: obj,
                    name: method.name.clone(),
                    sig: method.sig.clone(),
                    is_static: method.is_static,
                    args: snap_args,
                    first,
                },
                pre_next_handle: ctx_jni.objects.next_handle(),
            };
            DEFERRED_JS_CALL.with(|c| *c.borrow_mut() = Some(call));
            return true;
        }

        // SAFETY: `JsCtxGuard` 保证 `raw_ctx` 指向当前线程存活的 QuickJS 上下文
        let js_ctx: Ctx<'js> = unsafe { Ctx::from_raw(raw_ctx) };
        let _obj_guard = ActiveObjectsGuard::enter(ctx_jni.objects);

        if let Ok(func) = pfn.restore(&js_ctx) {
            if let Ok(info) = Object::new(js_ctx.clone()) {
                let _ = info.set("kind", kind);
                let _ = info.set("className", norm_cls.as_str());
                let _ = info.set("thisObj", obj.map(|r| r.0 as f64).unwrap_or(0.0));
                let _ = info.set("name", method.name.as_str());
                let _ = info.set("sig", method.sig.as_str());
                let _ = info.set("isStatic", method.is_static);
                if let Ok(js_args) = rquickjs::Array::new(js_ctx.clone()) {
                    for (i, a) in args.iter().enumerate() {
                        if let Ok(v) = jvalue_to_js(&js_ctx, a, ctx_jni.objects) {
                            let _ = js_args.set(i, v);
                        }
                    }
                    let _ = info.set("args", js_args);
                }
                match func.call::<_, Value<'js>>((info,)) {
                    Ok(ret) => {
                        if !ret.is_undefined() {
                            f(&js_ctx, ret, ctx_jni.objects);
                            return true;
                        }
                    }
                    Err(err) => {
                        let detail = crate::script::hooks::format_js_error(&js_ctx, err);
                        tracing::error!(
                            target: "runidbg::jni",
                            kind = %kind,
                            class = %norm_cls,
                            method = %method.name,
                            sig = %method.sig,
                            error = %detail,
                            "JS JNI onUnhandled 回调异常"
                        );
                        eprintln!(
                            "[JS JNI onUnhandled ERROR] {kind} {norm_cls}.{}{}: {detail}",
                            method.name, method.sig
                        );
                    }
                }
            }
        }
        false
    }

    /// [`Self::invoke_unhandled`] after the built-in model had nothing, without asking a host a
    /// second time that declined in [`Self::ask_host_first`].
    #[allow(clippy::too_many_arguments)]
    fn unhandled_unless<'js>(
        &self,
        asked: Option<bool>,
        ctx_jni: &mut JniContext<'_>,
        kind: &str,
        class_name: &str,
        obj: Option<JObjectRef>,
        method: &MethodDesc,
        args: &[JValue],
        f: impl FnOnce(&Ctx<'js>, Value<'js>, &mut ObjectTable),
    ) -> bool {
        let ask = || self.invoke_unhandled(ctx_jni, kind, class_name, obj, method, args, f);
        if asked.is_some() {
            with_host_declined(ask)
        } else {
            ask()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_js<'js>(
        &self,
        ctx_jni: &mut JniContext<'_>,
        kind: &str,
        class_name: &str,
        obj: Option<JObjectRef>,
        method: &MethodDesc,
        args: &[JValue],
        f: impl FnOnce(&Ctx<'js>, Value<'js>, &mut ObjectTable),
    ) -> bool {
        let mut cb = Some(f);
        if self.invoke_hook(ctx_jni, class_name, obj, method, args, |c, v, o| {
            if let Some(func) = cb.take() {
                func(c, v, o);
            }
        }) {
            return true;
        }
        if let Some(func) = cb {
            return self.invoke_unhandled(ctx_jni, kind, class_name, obj, method, args, func);
        }
        false
    }
}

fn jvalue_to_js<'js>(
    ctx: &Ctx<'js>,
    val: &JValue,
    objects: &ObjectTable,
) -> rquickjs::Result<Value<'js>> {
    match *val {
        JValue::Void => Ok(Value::new_undefined(ctx.clone())),
        JValue::Boolean(b) => Ok(Value::new_bool(ctx.clone(), b)),
        JValue::Byte(v) => Ok(Value::new_int(ctx.clone(), i32::from(v))),
        JValue::Char(v) => Ok(Value::new_int(ctx.clone(), i32::from(v))),
        JValue::Short(v) => Ok(Value::new_int(ctx.clone(), i32::from(v))),
        JValue::Int(v) => Ok(Value::new_int(ctx.clone(), v)),
        JValue::Long(v) => Ok(Value::new_number(ctx.clone(), v as f64)),
        JValue::Float(v) => Ok(Value::new_float(ctx.clone(), f64::from(v))),
        JValue::Double(v) => Ok(Value::new_float(ctx.clone(), v)),
        JValue::Object(r) => {
            if r.is_null() {
                Ok(Value::new_null(ctx.clone()))
            } else if let Some(s) = objects.get_string(r) {
                Ok(rquickjs::String::from_str(ctx.clone(), s)?.into_value())
            } else {
                Ok(Value::new_number(ctx.clone(), r.0 as f64))
            }
        }
    }
}

fn js_to_jobject<'js>(val: Value<'js>, objects: &mut ObjectTable) -> JObjectRef {
    let r = js_to_jobject_inner(val, objects);
    let pre_next = HOOK_PRE_NEXT_HANDLE.with(Cell::get);
    // 仅对 ObjectTable 句柄空间 (>= 0x1000_0001) 中在本次 Hook 之前已分配的句柄追加 retain_local，
    // 保留用户手工返回的低位占位桩句柄 (< 0x1000_0001) 而不误清零
    if r.0 >= 0x1000_0001 && pre_next != 0 && r.0 < pre_next {
        return objects.retain_local(r);
    }
    r
}

/// [`js_to_jobject`], with a JS string as `char[]` where the member is declared so.
fn js_to_jobject_or_chars<'js>(
    val: Value<'js>,
    objects: &mut ObjectTable,
    chars: bool,
) -> JObjectRef {
    if chars {
        if let Some(Ok(s)) = val.as_string().map(|s| s.to_string()) {
            return objects.add_char_array(s.encode_utf16().collect::<Vec<u16>>());
        }
    }
    js_to_jobject(val, objects)
}

fn js_to_jobject_inner<'js>(val: Value<'js>, objects: &mut ObjectTable) -> JObjectRef {
    if val.is_null() || val.is_undefined() {
        return JObjectRef::NULL;
    }
    if let Some(s) = val.as_string() {
        if let Ok(rust_s) = s.to_string() {
            return objects.add_string(rust_s);
        }
    }
    if let Some(n) = val.as_number() {
        return JObjectRef(if n.is_finite() && n >= 0.0 {
            n as u64
        } else {
            0
        });
    }
    if let Some(bi) = val.as_big_int() {
        if let Ok(v) = bi.clone().to_i64() {
            return JObjectRef(v as u64);
        }
    }
    if let Ok(ta) = TypedArray::<u8>::from_value(val.clone()) {
        if let Some(slice) = ta.as_bytes() {
            return objects.add_byte_array(slice.to_vec());
        }
    }
    if let Ok(ta) = TypedArray::<u16>::from_value(val.clone()) {
        if let Some(raw) = ta.as_bytes() {
            let chars: Vec<u16> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect();
            return objects.add_char_array(chars);
        }
    }
    if let Ok(ta) = TypedArray::<i16>::from_value(val.clone()) {
        if let Some(raw) = ta.as_bytes() {
            let shorts: Vec<i16> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| i16::from_le_bytes(c))
                .collect();
            return objects.add_short_array(shorts);
        }
    }
    if let Ok(ta) = TypedArray::<i32>::from_value(val.clone()) {
        if let Some(raw) = ta.as_bytes() {
            let ints: Vec<i32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| i32::from_le_bytes(c))
                .collect();
            return objects.add_int_array(ints);
        }
    }
    if let Ok(ta) = TypedArray::<i64>::from_value(val.clone()) {
        if let Some(raw) = ta.as_bytes() {
            let longs: Vec<i64> = raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| i64::from_le_bytes(c))
                .collect();
            return objects.add_long_array(longs);
        }
    }
    if let Ok(ta) = TypedArray::<f32>::from_value(val.clone()) {
        if let Some(raw) = ta.as_bytes() {
            let floats: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            return objects.add_float_array(floats);
        }
    }
    if let Ok(ta) = TypedArray::<f64>::from_value(val.clone()) {
        if let Some(raw) = ta.as_bytes() {
            let doubles: Vec<f64> = raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| f64::from_le_bytes(c))
                .collect();
            return objects.add_double_array(doubles);
        }
    }
    if let Some(arr) = val.as_array() {
        let mut elems = Vec::with_capacity(arr.len());
        for i in 0..arr.len() {
            let elem = arr
                .get::<Value<'js>>(i)
                .map(|v| js_to_jobject_inner(v, objects))
                .unwrap_or(JObjectRef::NULL);
            elems.push(elem);
        }
        return objects.add_local(crate::jni::JObject::ObjectArray(elems));
    }
    JObjectRef::NULL
}

fn js_to_bool(val: &Value<'_>) -> bool {
    if let Some(b) = val.as_bool() {
        b
    } else if let Some(n) = val.as_number() {
        n != 0.0
    } else {
        false
    }
}

fn js_to_i64(val: &Value<'_>) -> i64 {
    if let Some(i) = val.as_int() {
        i64::from(i)
    } else if let Some(n) = val.as_number() {
        n as i64
    } else if let Some(bi) = val.as_big_int() {
        bi.clone().to_i64().unwrap_or(0)
    } else if let Some(b) = val.as_bool() {
        i64::from(b)
    } else {
        0
    }
}

fn js_to_f64(val: &Value<'_>) -> f64 {
    val.as_number().unwrap_or(0.0)
}

impl JniHandler for JsJniHandler {
    fn host_owns_state(&self) -> bool {
        self.table.borrow().host_first
    }

    fn get_superclass(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
    ) -> Option<Option<String>> {
        if !self.host_owns_state() {
            return None;
        }
        let pseudo = MethodDesc {
            class_name: class_name.to_string(),
            name: "getSuperclass".to_string(),
            sig: "()Ljava/lang/Class;".to_string(),
            is_static: true,
        };
        let mut out: Option<Option<String>> = None;
        let asked = self.ask_host_first(
            ctx,
            "GetSuperclass",
            class_name,
            None,
            &pseudo,
            &[],
            |_, v, objs| {
                if v.is_null() {
                    out = Some(None);
                } else {
                    let r = js_to_jobject(v, objs);
                    out = Some(objs.object_class_name(r).map(str::to_string));
                }
            },
        );
        if asked == Some(true) {
            out.or(Some(None))
        } else {
            None
        }
    }

    fn is_assignable_from(
        &mut self,
        ctx: &mut JniContext<'_>,
        sub: &str,
        _sub_ref: JObjectRef,
        _sup: &str,
        sup_ref: JObjectRef,
    ) -> Option<bool> {
        if !self.host_owns_state() {
            return None;
        }
        let pseudo = MethodDesc {
            class_name: sub.to_string(),
            name: "isAssignableFrom".to_string(),
            sig: "(Ljava/lang/Class;)Z".to_string(),
            is_static: true,
        };
        let mut out = false;
        let asked = self.ask_host_first(
            ctx,
            "IsAssignableFrom",
            sub,
            None,
            &pseudo,
            &[JValue::Object(sup_ref)],
            |_, v, _| out = js_to_bool(&v),
        );
        (asked == Some(true)).then_some(out)
    }

    fn is_instance_of(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        obj_cls: &str,
        _target_cls: &str,
        target_ref: JObjectRef,
    ) -> Option<bool> {
        if !self.host_owns_state() {
            return None;
        }
        let pseudo = MethodDesc {
            class_name: obj_cls.to_string(),
            name: "isInstanceOf".to_string(),
            sig: "(Ljava/lang/Class;)Z".to_string(),
            is_static: false,
        };
        let mut out = false;
        let asked = self.ask_host_first(
            ctx,
            "IsInstanceOf",
            obj_cls,
            Some(obj),
            &pseudo,
            &[JValue::Object(target_ref)],
            |_, v, _| out = js_to_bool(&v),
        );
        (asked == Some(true)).then_some(out)
    }

    fn hooks_method(&self, class_name: &str, name: &str, sig: &str) -> bool {
        self.table.borrow().has_exact(class_name, name, sig)
    }

    fn call_object_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        let cls = ctx
            .objects
            .object_class_name(obj)
            .map(str::to_string)
            .unwrap_or_else(|| method.class_name.clone());
        let mut out = JObjectRef::NULL;
        let ret_char_array = method.sig.starts_with('(') && method.sig.ends_with(")[C");
        if self.invoke_hook(ctx, &cls, Some(obj), method, args, |_, v, objs| {
            if ret_char_array {
                if let Some(s) = v.as_string() {
                    if let Ok(rust_s) = s.to_string() {
                        out = objs.add_char_array(rust_s.encode_utf16().collect::<Vec<u16>>());
                        return;
                    }
                }
            }
            out = js_to_jobject(v, objs);
        }) {
            return out;
        }
        let default_ret = default_call_object_method(ctx, obj, method, args);
        if !default_ret.is_null() {
            return default_ret;
        }
        if self.invoke_unhandled(ctx, "CallObjectMethod", &cls, Some(obj), method, args, |_, v, objs| {
            if ret_char_array {
                if let Some(s) = v.as_string() {
                    if let Ok(rust_s) = s.to_string() {
                        out = objs.add_char_array(rust_s.encode_utf16().collect::<Vec<u16>>());
                        return;
                    }
                }
            }
            out = js_to_jobject(v, objs);
        }) {
            return out;
        }
        JObjectRef::NULL
    }

    fn call_static_object_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        let kind = "CallStaticObjectMethod";
        let chars = method.sig.starts_with('(') && method.sig.ends_with(")[C");
        let mut out = JObjectRef::NULL;
        if self.invoke_hook(ctx, class_name, None, method, args, |_, v, objs| {
            out = js_to_jobject_or_chars(v, objs, chars);
        }) {
            return out;
        }
        let asked = self.ask_host_first(ctx, kind, class_name, None, method, args, |_, v, objs| {
            out = js_to_jobject_or_chars(v, objs, chars);
        });
        if asked == Some(true) {
            return out;
        }
        if let Some(r) = default_call_static_object_method(ctx, class_name, method, args) {
            return r;
        }
        self.unhandled_unless(asked, ctx, kind, class_name, None, method, args, |_, v, objs| {
            out = js_to_jobject_or_chars(v, objs, chars);
        });
        out
    }

    fn call_boolean_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> bool {
        let cls = ctx
            .objects
            .object_class_name(obj)
            .map(str::to_string)
            .unwrap_or_else(|| method.class_name.clone());
        let mut out = false;
        if self.invoke_hook(ctx, &cls, Some(obj), method, args, |_, v, _| {
            out = js_to_bool(&v);
        }) {
            return out;
        }
        if let Some(v) = try_default_call_boolean_method(ctx, obj, method, args) {
            return v;
        }
        self.invoke_unhandled(ctx, "CallBooleanMethod", &cls, Some(obj), method, args, |_, v, _| {
            out = js_to_bool(&v);
        });
        out
    }

    fn call_static_boolean_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> bool {
        let kind = "CallStaticBooleanMethod";
        let mut out = false;
        if self.invoke_hook(ctx, class_name, None, method, args, |_, v, _| out = js_to_bool(&v)) {
            return out;
        }
        let asked = self.ask_host_first(ctx, kind, class_name, None, method, args, |_, v, _| {
            out = js_to_bool(&v);
        });
        if asked == Some(true) {
            return out;
        }
        if let Some(v) = try_default_call_static_boolean_method(ctx, class_name, method, args) {
            return v;
        }
        self.unhandled_unless(asked, ctx, kind, class_name, None, method, args, |_, v, _| {
            out = js_to_bool(&v);
        });
        out
    }

    fn call_byte_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i8 {
        let cls = method.class_name.clone();
        let mut out = 0i8;
        self.invoke_js(ctx, "CallByteMethod", &cls, Some(obj), method, args, |_, v, _| {
            out = js_to_i64(&v) as i8;
        });
        out
    }

    fn call_char_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> u16 {
        let cls = ctx
            .objects
            .object_class_name(obj)
            .map(str::to_string)
            .unwrap_or_else(|| method.class_name.clone());
        let mut out = 0u16;
        if self.invoke_hook(ctx, &cls, Some(obj), method, args, |_, v, _| {
            out = js_to_i64(&v) as u16;
        }) {
            return out;
        }
        if let Some(v) = try_default_call_char_method(ctx, obj, method, args) {
            return v;
        }
        self.invoke_unhandled(ctx, "CallCharMethod", &cls, Some(obj), method, args, |_, v, _| {
            out = js_to_i64(&v) as u16;
        });
        out
    }

    fn call_short_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i16 {
        let cls = method.class_name.clone();
        let mut out = 0i16;
        self.invoke_js(ctx, "CallShortMethod", &cls, Some(obj), method, args, |_, v, _| {
            out = js_to_i64(&v) as i16;
        });
        out
    }

    fn call_int_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i32 {
        let cls = ctx
            .objects
            .object_class_name(obj)
            .map(str::to_string)
            .unwrap_or_else(|| method.class_name.clone());
        let mut out = 0i32;
        if self.invoke_hook(ctx, &cls, Some(obj), method, args, |_, v, _| {
            out = js_to_i64(&v) as i32;
        }) {
            return out;
        }
        if let Some(v) = try_default_call_int_method(ctx, obj, method, args) {
            return v;
        }
        self.invoke_unhandled(ctx, "CallIntMethod", &cls, Some(obj), method, args, |_, v, _| {
            out = js_to_i64(&v) as i32;
        });
        out
    }

    fn call_long_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i64 {
        let cls = ctx
            .objects
            .object_class_name(obj)
            .map(str::to_string)
            .unwrap_or_else(|| method.class_name.clone());
        let mut out = 0i64;
        if self.invoke_hook(ctx, &cls, Some(obj), method, args, |_, v, _| {
            out = js_to_i64(&v);
        }) {
            return out;
        }
        if let Some(v) = try_default_call_long_method(ctx, obj, method, args) {
            return v;
        }
        self.invoke_unhandled(ctx, "CallLongMethod", &cls, Some(obj), method, args, |_, v, _| {
            out = js_to_i64(&v);
        });
        out
    }

    fn call_float_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f32 {
        let cls = method.class_name.clone();
        let mut out = 0.0f32;
        self.invoke_js(ctx, "CallFloatMethod", &cls, Some(obj), method, args, |_, v, _| {
            out = js_to_f64(&v) as f32;
        });
        out
    }

    fn call_double_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f64 {
        let cls = method.class_name.clone();
        let mut out = 0.0f64;
        self.invoke_js(ctx, "CallDoubleMethod", &cls, Some(obj), method, args, |_, v, _| {
            out = js_to_f64(&v);
        });
        out
    }

    fn call_void_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) {
        let kind = "CallVoidMethod";
        let cls = ctx
            .objects
            .object_class_name(obj)
            .map(str::to_string)
            .unwrap_or_else(|| method.class_name.clone());
        if self.invoke_hook(ctx, &cls, Some(obj), method, args, |_, _, _| {}) {
            return;
        }
        // `AllocObject` made the object; its constructor decides who owns it.
        let asked = if method.name == "<init>" {
            self.ask_host_first(ctx, kind, &cls, Some(obj), method, args, |_, _, _| {})
        } else {
            None
        };
        if asked == Some(true) || try_default_call_void_method(ctx, obj, method, args) {
            return;
        }
        self.unhandled_unless(asked, ctx, kind, &cls, Some(obj), method, args, |_, _, _| {});
    }

    fn call_static_byte_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i8 {
        let mut out = 0i8;
        self.invoke_js(ctx, "CallStaticByteMethod", class_name, None, method, args, |_, v, _| {
            out = js_to_i64(&v) as i8;
        });
        out
    }

    fn call_static_char_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> u16 {
        let mut out = 0u16;
        self.invoke_js(ctx, "CallStaticCharMethod", class_name, None, method, args, |_, v, _| {
            out = js_to_i64(&v) as u16;
        });
        out
    }

    fn call_static_short_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i16 {
        let mut out = 0i16;
        self.invoke_js(ctx, "CallStaticShortMethod", class_name, None, method, args, |_, v, _| {
            out = js_to_i64(&v) as i16;
        });
        out
    }

    fn call_static_int_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i32 {
        let mut out = 0i32;
        self.invoke_js(ctx, "CallStaticIntMethod", class_name, None, method, args, |_, v, _| {
            out = js_to_i64(&v) as i32;
        });
        out
    }

    fn call_static_long_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i64 {
        let kind = "CallStaticLongMethod";
        let mut out = 0i64;
        if self.invoke_hook(ctx, class_name, None, method, args, |_, v, _| out = js_to_i64(&v)) {
            return out;
        }
        let asked = self.ask_host_first(ctx, kind, class_name, None, method, args, |_, v, _| {
            out = js_to_i64(&v);
        });
        if asked == Some(true) {
            return out;
        }
        if let Some(v) = try_default_call_static_long_method(ctx, class_name, method, args) {
            return v;
        }
        self.unhandled_unless(asked, ctx, kind, class_name, None, method, args, |_, v, _| {
            out = js_to_i64(&v);
        });
        out
    }

    fn call_static_float_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f32 {
        let mut out = 0.0f32;
        self.invoke_js(ctx, "CallStaticFloatMethod", class_name, None, method, args, |_, v, _| {
            out = js_to_f64(&v) as f32;
        });
        out
    }

    fn call_static_double_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f64 {
        let mut out = 0.0f64;
        self.invoke_js(ctx, "CallStaticDoubleMethod", class_name, None, method, args, |_, v, _| {
            out = js_to_f64(&v);
        });
        out
    }

    fn call_static_void_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) {
        let kind = "CallStaticVoidMethod";
        if self.invoke_hook(ctx, class_name, None, method, args, |_, _, _| {}) {
            return;
        }
        let asked = self.ask_host_first(ctx, kind, class_name, None, method, args, |_, _, _| {});
        if asked == Some(true) || try_default_call_static_void_method(ctx, class_name, method, args)
        {
            return;
        }
        self.unhandled_unless(asked, ctx, kind, class_name, None, method, args, |_, _, _| {});
    }

    fn new_object(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        let mut out = JObjectRef::NULL;
        if self.invoke_hook(ctx, class_name, None, method, args, |_, v, objs| {
            out = js_to_jobject(v, objs);
        }) {
            return out;
        }
        let asked =
            self.ask_host_first(ctx, "NewObject", class_name, None, method, args, |_, v, objs| {
                out = js_to_jobject(v, objs);
            });
        if asked == Some(true) {
            return out;
        }
        if let Some(builtin) =
            crate::jni::handler::try_default_new_object(ctx, class_name, method, args)
        {
            return builtin;
        }
        if self.unhandled_unless(
            asked,
            ctx,
            "NewObject",
            class_name,
            None,
            method,
            args,
            |_, v, objs| out = js_to_jobject(v, objs),
        ) {
            return out;
        }
        ctx.objects.add_local(crate::jni::JObject::Custom {
            class_name: class_name.to_string(),
            fields: Default::default(),
        })
    }

    fn get_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> JObjectRef {
        let cls = ctx
            .objects
            .object_class_name(obj)
            .map(str::to_string)
            .unwrap_or_else(|| field.class_name.clone());
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: false,
        };
        let mut out = JObjectRef::NULL;
        let is_char_array = field.sig == "[C";
        if self.invoke_hook(ctx, &cls, Some(obj), &pseudo, &[], |_, v, objs| {
            if is_char_array {
                if let Some(s) = v.as_string() {
                    if let Ok(rust_s) = s.to_string() {
                        out = objs.add_char_array(rust_s.encode_utf16().collect::<Vec<u16>>());
                        return;
                    }
                }
            }
            out = js_to_jobject(v, objs);
        }) {
            return out;
        }
        let default_ret = crate::jni::handler::default_get_object_field(ctx, obj, field);
        if !default_ret.is_null() {
            return default_ret;
        }
        if self.invoke_unhandled(ctx, "GetObjectField", &cls, Some(obj), &pseudo, &[], |_, v, objs| {
            if is_char_array {
                if let Some(s) = v.as_string() {
                    if let Ok(rust_s) = s.to_string() {
                        out = objs.add_char_array(rust_s.encode_utf16().collect::<Vec<u16>>());
                        return;
                    }
                }
            }
            out = js_to_jobject(v, objs);
        }) {
            return out;
        }
        JObjectRef::NULL
    }

    fn get_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> bool {
        let cls = ctx
            .objects
            .object_class_name(obj)
            .map(str::to_string)
            .unwrap_or_else(|| field.class_name.clone());
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: false,
        };
        let mut out = false;
        self.invoke_js(ctx, "GetBooleanField", &cls, Some(obj), &pseudo, &[], |_, v, _| {
            out = js_to_bool(&v);
        });
        out
    }

    fn get_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i8 {
        let cls = ctx
            .objects
            .object_class_name(obj)
            .map(str::to_string)
            .unwrap_or_else(|| field.class_name.clone());
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: false,
        };
        let mut out = 0i8;
        self.invoke_js(ctx, "GetByteField", &cls, Some(obj), &pseudo, &[], |_, v, _| {
            out = js_to_i64(&v) as i8;
        });
        out
    }

    fn get_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> u16 {
        let cls = ctx
            .objects
            .object_class_name(obj)
            .map(str::to_string)
            .unwrap_or_else(|| field.class_name.clone());
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: false,
        };
        let mut out = 0u16;
        self.invoke_js(ctx, "GetCharField", &cls, Some(obj), &pseudo, &[], |_, v, _| {
            out = js_to_i64(&v) as u16;
        });
        out
    }

    fn get_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i16 {
        let cls = ctx
            .objects
            .object_class_name(obj)
            .map(str::to_string)
            .unwrap_or_else(|| field.class_name.clone());
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: false,
        };
        let mut out = 0i16;
        self.invoke_js(ctx, "GetShortField", &cls, Some(obj), &pseudo, &[], |_, v, _| {
            out = js_to_i64(&v) as i16;
        });
        out
    }

    fn get_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i32 {
        let cls = ctx
            .objects
            .object_class_name(obj)
            .map(str::to_string)
            .unwrap_or_else(|| field.class_name.clone());
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: false,
        };
        let mut out = 0i32;
        self.invoke_js(ctx, "GetIntField", &cls, Some(obj), &pseudo, &[], |_, v, _| {
            out = js_to_i64(&v) as i32;
        });
        out
    }

    fn get_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i64 {
        let cls = ctx
            .objects
            .object_class_name(obj)
            .map(str::to_string)
            .unwrap_or_else(|| field.class_name.clone());
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: false,
        };
        let mut out = 0i64;
        self.invoke_js(ctx, "GetLongField", &cls, Some(obj), &pseudo, &[], |_, v, _| {
            out = js_to_i64(&v);
        });
        out
    }

    fn get_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> f32 {
        let cls = ctx
            .objects
            .object_class_name(obj)
            .map(str::to_string)
            .unwrap_or_else(|| field.class_name.clone());
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: false,
        };
        let mut out = 0.0f32;
        self.invoke_js(ctx, "GetFloatField", &cls, Some(obj), &pseudo, &[], |_, v, _| {
            out = js_to_f64(&v) as f32;
        });
        out
    }

    fn get_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> f64 {
        let cls = ctx
            .objects
            .object_class_name(obj)
            .map(str::to_string)
            .unwrap_or_else(|| field.class_name.clone());
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: false,
        };
        let mut out = 0.0f64;
        self.invoke_js(ctx, "GetDoubleField", &cls, Some(obj), &pseudo, &[], |_, v, _| {
            out = js_to_f64(&v);
        });
        out
    }

    fn get_static_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> JObjectRef {
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: true,
        };
        let mut out = JObjectRef::NULL;
        let is_char_array = field.sig == "[C";
        if self.invoke_hook(ctx, class_name, None, &pseudo, &[], |_, v, objs| {
            if is_char_array {
                if let Some(s) = v.as_string() {
                    if let Ok(rust_s) = s.to_string() {
                        out = objs.add_char_array(rust_s.encode_utf16().collect::<Vec<u16>>());
                        return;
                    }
                }
            }
            out = js_to_jobject(v, objs);
        }) {
            return out;
        }
        // `Build.*` comes from the emulated device and `Integer.TYPE` is a constant.
        if class_name.starts_with("android/os/Build") || field.name == "TYPE" {
            return JObjectRef::NULL;
        }
        let kind = "GetStaticObjectField";
        if self.ask_host_first(ctx, kind, class_name, None, &pseudo, &[], |_, v, objs| {
            out = js_to_jobject_or_chars(v, objs, is_char_array);
        }) == Some(true)
        {
            crate::jni::env::set_last_jni_hook_id(Some(0));
        }
        out
    }

    fn get_static_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> bool {
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: true,
        };
        let mut out = false;
        if self.invoke_hook(ctx, class_name, None, &pseudo, &[], |_, v, _| {
            out = js_to_bool(&v);
        }) {
            return out;
        }
        if self.ask_host_first(ctx, "GetStaticBooleanField", class_name, None, &pseudo, &[], |_, v, _| {
            out = js_to_bool(&v);
        }) == Some(true)
        {
            crate::jni::env::set_last_jni_hook_id(Some(0));
        }
        out
    }

    fn get_static_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i8 {
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: true,
        };
        let mut out = 0i8;
        if self.invoke_hook(ctx, class_name, None, &pseudo, &[], |_, v, _| {
            out = js_to_i64(&v) as i8;
        }) {
            return out;
        }
        if self.ask_host_first(ctx, "GetStaticByteField", class_name, None, &pseudo, &[], |_, v, _| {
            out = js_to_i64(&v) as i8;
        }) == Some(true)
        {
            crate::jni::env::set_last_jni_hook_id(Some(0));
        }
        out
    }

    fn get_static_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> u16 {
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: true,
        };
        let mut out = 0u16;
        if self.invoke_hook(ctx, class_name, None, &pseudo, &[], |_, v, _| {
            out = js_to_i64(&v) as u16;
        }) {
            return out;
        }
        if self.ask_host_first(ctx, "GetStaticCharField", class_name, None, &pseudo, &[], |_, v, _| {
            out = js_to_i64(&v) as u16;
        }) == Some(true)
        {
            crate::jni::env::set_last_jni_hook_id(Some(0));
        }
        out
    }

    fn get_static_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i16 {
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: true,
        };
        let mut out = 0i16;
        if self.invoke_hook(ctx, class_name, None, &pseudo, &[], |_, v, _| {
            out = js_to_i64(&v) as i16;
        }) {
            return out;
        }
        if self.ask_host_first(ctx, "GetStaticShortField", class_name, None, &pseudo, &[], |_, v, _| {
            out = js_to_i64(&v) as i16;
        }) == Some(true)
        {
            crate::jni::env::set_last_jni_hook_id(Some(0));
        }
        out
    }

    fn get_static_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i32 {
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: true,
        };
        let mut out = 0i32;
        if self.invoke_hook(ctx, class_name, None, &pseudo, &[], |_, v, _| {
            out = js_to_i64(&v) as i32;
        }) {
            return out;
        }
        if class_name == "android/os/Build$VERSION" && field.name == "SDK_INT" {
            return 0;
        }
        if self.ask_host_first(ctx, "GetStaticIntField", class_name, None, &pseudo, &[], |_, v, _| {
            out = js_to_i64(&v) as i32;
        }) == Some(true)
        {
            crate::jni::env::set_last_jni_hook_id(Some(0));
        }
        out
    }

    fn get_static_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i64 {
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: true,
        };
        let mut out = 0i64;
        if self.invoke_hook(ctx, class_name, None, &pseudo, &[], |_, v, _| {
            out = js_to_i64(&v);
        }) {
            return out;
        }
        if self.ask_host_first(ctx, "GetStaticLongField", class_name, None, &pseudo, &[], |_, v, _| {
            out = js_to_i64(&v);
        }) == Some(true)
        {
            crate::jni::env::set_last_jni_hook_id(Some(0));
        }
        out
    }

    fn get_static_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> f32 {
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: true,
        };
        let mut out = 0.0f32;
        if self.invoke_hook(ctx, class_name, None, &pseudo, &[], |_, v, _| {
            out = js_to_f64(&v) as f32;
        }) {
            return out;
        }
        if self.ask_host_first(ctx, "GetStaticFloatField", class_name, None, &pseudo, &[], |_, v, _| {
            out = js_to_f64(&v) as f32;
        }) == Some(true)
        {
            crate::jni::env::set_last_jni_hook_id(Some(0));
        }
        out
    }

    fn get_static_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> f64 {
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: true,
        };
        let mut out = 0.0f64;
        if self.invoke_hook(ctx, class_name, None, &pseudo, &[], |_, v, _| {
            out = js_to_f64(&v);
        }) {
            return out;
        }
        if self.ask_host_first(ctx, "GetStaticDoubleField", class_name, None, &pseudo, &[], |_, v, _| {
            out = js_to_f64(&v);
        }) == Some(true)
        {
            crate::jni::env::set_last_jni_hook_id(Some(0));
        }
        out
    }

    fn set_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: JValue,
    ) {
        // Keep the local `Custom` object coherent unless the host owns state (avoiding stale shadows).
        if !self.host_owns_state() {
            if let Some(crate::jni::JObject::Custom { fields, .. }) = ctx.objects.get_mut(obj) {
                fields.insert(field.name.clone(), value);
            }
        }
        let cls = ctx
            .objects
            .object_class_name(obj)
            .map(str::to_string)
            .unwrap_or_else(|| field.class_name.clone());
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: false,
        };
        let kind = set_field_kind(&field.sig, false);
        self.invoke_js(ctx, kind, &cls, Some(obj), &pseudo, &[value], |_, _, _| {});
    }

    fn set_static_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: JValue,
    ) {
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: true,
        };
        let kind = set_field_kind(&field.sig, true);
        self.invoke_js(ctx, kind, class_name, None, &pseudo, &[value], |_, _, _| {});
    }

    fn on_unhandled_static_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        kind: &str,
        class_name: &str,
        field: &FieldDesc,
    ) -> Option<JValue> {
        let pseudo = MethodDesc {
            class_name: field.class_name.clone(),
            name: field.name.clone(),
            sig: field.sig.clone(),
            is_static: true,
        };
        let is_char_array = field.sig == "[C";
        let mut out: Option<JValue> = None;
        if self.invoke_unhandled(ctx, kind, class_name, None, &pseudo, &[], |_, v, objs| {
            out = Some(match kind {
                "GetStaticObjectField" => {
                    if is_char_array {
                        if let Some(s) = v.as_string() {
                            if let Ok(rust_s) = s.to_string() {
                                out = Some(JValue::Object(
                                    objs.add_char_array(rust_s.encode_utf16().collect::<Vec<u16>>()),
                                ));
                                return;
                            }
                        }
                    }
                    JValue::Object(js_to_jobject(v, objs))
                }
                "GetStaticBooleanField" => JValue::Boolean(js_to_bool(&v)),
                "GetStaticByteField" => JValue::Byte(js_to_i64(&v) as i8),
                "GetStaticCharField" => JValue::Char(js_to_i64(&v) as u16),
                "GetStaticShortField" => JValue::Short(js_to_i64(&v) as i16),
                "GetStaticIntField" => JValue::Int(js_to_i64(&v) as i32),
                "GetStaticLongField" => JValue::Long(js_to_i64(&v)),
                "GetStaticFloatField" => JValue::Float(js_to_f64(&v) as f32),
                "GetStaticDoubleField" => JValue::Double(js_to_f64(&v)),
                _ => JValue::Void,
            });
        }) {
            return out;
        }
        None
    }
}

/// The JNI `Set*Field` / `SetStatic*Field` function name for a field signature.
fn set_field_kind(sig: &str, is_static: bool) -> &'static str {
    match (sig.as_bytes().first(), is_static) {
        (Some(b'Z'), false) => "SetBooleanField",
        (Some(b'B'), false) => "SetByteField",
        (Some(b'C'), false) => "SetCharField",
        (Some(b'S'), false) => "SetShortField",
        (Some(b'I'), false) => "SetIntField",
        (Some(b'J'), false) => "SetLongField",
        (Some(b'F'), false) => "SetFloatField",
        (Some(b'D'), false) => "SetDoubleField",
        (_, false) => "SetObjectField",
        (Some(b'Z'), true) => "SetStaticBooleanField",
        (Some(b'B'), true) => "SetStaticByteField",
        (Some(b'C'), true) => "SetStaticCharField",
        (Some(b'S'), true) => "SetStaticShortField",
        (Some(b'I'), true) => "SetStaticIntField",
        (Some(b'J'), true) => "SetStaticLongField",
        (Some(b'F'), true) => "SetStaticFloatField",
        (Some(b'D'), true) => "SetStaticDoubleField",
        (_, true) => "SetStaticObjectField",
    }
}
