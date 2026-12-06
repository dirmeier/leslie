# 0003. No third-party dependencies

Status: accepted (2026-12-05)

## Context

`leslie` ships as one static binary that the user copies to a cluster. A
library adds a build step and a license to check. It can also fail in a static
link: NVML cannot load in a static binary, for example. The code must stay
small enough to read in one sitting.

## Decision

The program uses the C++ standard library and the system calls of Linux, and
nothing else. GoogleTest is used for the tests only. The release is one static
binary. There is no JSON library, no Abseil and no NVML.

## Consequences

- The worker finds GPUs by running `nvidia-smi` (`run_and_capture` in
  `src/process.cpp`). It does not link a library.
- Small helpers live in `src/util.hpp` and in the modules that need them.
- `leslie` never calls `getpwuid` or `getpwnam`. A static glibc cannot load
  the name-service modules, so these calls fail for LDAP users. It uses `$HOME`
  and `gethostname()`.
- The build needs only a compiler, Meson, Ninja and `pkg-config`. The tests
  also need GoogleTest, which Meson fetches if the system has none.

Do not suggest again unless: the standard library cannot do something that the
project needs, a short helper in `leslie` cannot replace it, and the user
accepts the new dependency in the static binary.
