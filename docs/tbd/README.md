# Parked work

Each file holds one change that was written and tried but not merged: why it matters, what is still
missing, and the patch. The patches are independent and were cut on 2026-12-23 against the working
tree of that day (`b90a395` plus uncommitted changes).

| File | Change |
|---|---|
| [FORK-WAITPID.md](FORK-WAITPID.md) | run the child of a `fork` first and return its real exit status |
| [OPENAT-ALIASES.md](OPENAT-ALIASES.md) | `openat`, `open64`, `openat64` as library calls |
| [APEX-LIBRARY-PATHS.md](APEX-LIBRARY-PATHS.md) | real Android paths for libc, libm and libdl |
| [BUILD-FIXES.md](BUILD-FIXES.md) | build on Linux without extra flags |
| [DEBUG-HELPERS.md](DEBUG-HELPERS.md) | tracing and override variables, for reference |
