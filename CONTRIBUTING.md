# Contributing to the Project

Thank you for your interest in contributing to this project! We welcome
contributions from everyone. Here are some guidelines to help you get started:

## Getting Started

The dev cycle is triven by the command runner `just` (basically just make). Look at the justfile
to see the available commands. You can run `just` to see a list of all tasks.

A nixos environment is used to lock down the dev environment. You can use `nix
develop` to enter or alternatively there is a .envrc file to automatically
enable the environment when you enter the directory using direnv.

On native Windows, `.envrc` uses shly instead of Nix and installs the pinned
TinyCC from `shly.windows.env` into the checkout's ignored `.shly` directory.
Install shly first, then run `direnv allow` with direnv configured to use Git
Bash rather than WSL Bash. Windows direnv still needs Bash to evaluate `.envrc`.
Linux, macOS, and WSL retain the existing Nix environment.

For native Windows direnv, set `$env:HOME = $env:USERPROFILE` in PowerShell
before invoking direnv, and configure `~/.config/direnv/direnv.toml`:

```toml
[global]
bash_path = "C:/Program Files/Git/bin/bash.exe"
```

Adjust the path to your Git installation. Use direnv's `pwsh` hook/export target
for PowerShell, rather than `powershell`.

Without direnv, activate the same tools in PowerShell from the project root:

```powershell
. .\scripts\shly-windows.ps1
tcc -v
```

The helper also works from other working directories. It reuses cached packages
offline and puts the native `tcc.exe` on PATH for compiler discovery. It does not
replace the compiler selected explicitly by `CC` or install the project's other
build tools. To test recipes from a local shly checkout, set `SHLY_RECIPE_SOURCE`
to that checkout's absolute `recipes` directory before activation.

to run the tests, you simply run:

```bash
just test
```

## Native builds

Run `just build` or `just build-c` to build `datamunge_c` in `build/c/`.
Only a C17 compiler is needed. Run `just build-cpp` to build
`datamunge_cpp` with a C++23 compiler. The recipe builds or reuses
`datamunge_c` and links to it from a separate CMake build tree.

`just clean-build` recompiles the C library with ccache disabled.
`just clean-build-cpp` does the same for both libraries. `just rebuild` cleans
and recompiles the C library with the selected compiler launcher. Run `just test`
for the Debug C and C++ CTest suite.

To build and install with CMake directly, select which libraries to build.

```sh
cmake -S . -B build/c-install -DDATAMUNGE_BUILD_CPP=OFF
cmake --build build/c-install
cmake --install build/c-install --prefix "$PWD/build/prefix-c"

cmake -S . -B build/cpp-install -DDATAMUNGE_BUILD_C=OFF \
  -DCMAKE_PREFIX_PATH="$PWD/build/prefix-c"
cmake --build build/cpp-install
cmake --install build/cpp-install --prefix "$PWD/build/prefix-cpp"
```

C consumers use `find_package(datamunge_c CONFIG REQUIRED)` and link
`datamunge::datamunge_c` or use `pkg-config datamunge_c`. C++ consumers use
`find_package(datamunge_cpp CONFIG REQUIRED)` and link
`datamunge::datamunge_cpp` or use `pkg-config datamunge_cpp`.
If installed into separate prefixes, put both on the package search path.
When linking manually with pkg-config, make both shared-library directories
available to the runtime loader.
The existing `datamunge` package lookup remains an alias for the C++ API.

Some APIs are still being ported. The C library exposes the ported APIs, and
the C++ library also includes implementations for APIs awaiting a C port.

The C library uses native 128-bit integers where supported and falls back to
two 64-bit words otherwise. Pass `-DDATAMUNGE_FORCE_SOFTWARE_INT128=ON` to
exercise the fallback on GCC or Clang. Use the exported CMake target or
`pkg-config --cflags datamunge_c` when consuming a software build so the
consumer and library agree on the representation of wide values.

The C library detects native complex arithmetic and thread-local storage at
configure time. It can use pairs of real and imaginary coordinates for complex
arithmetic and operating-system storage keys for per-thread state. To exercise
these fallbacks on a compiler with native support, pass
`-DDATAMUNGE_FORCE_SOFTWARE_COMPLEX=ON` and
`-DDATAMUNGE_FORCE_SOFTWARE_THREAD_LOCAL=ON` to CMake.

A change of compiler or generator can select a separate CMake tree. Each
directory's `.native-directory` file gives the active relative path.
The repository-level `compile_commands.json` includes the active tree first
and is refreshed when a compilation database changes.

The local C development recipes (`just build`, `just rebuild`, and
`just clean-build`) prefer TinyCC (`tcc`). Enter `nix develop .#c-tools`
once and run the recipes inside that shell. It supplies the native build
tools independently of the library packages. For direnv, set
`DATAMUNGE_DEVSHELL=c-tools` in `.envrc.local`.

The default and `cpp-tools` Nix shells also provide TinyCC on supported
platforms. If TinyCC is unavailable, the recipes try Clang, then use CMake's
compiler selection. Set `CC=gcc` or `CC=clang` to override the development
default. You can also supply a CMake compiler or toolchain through
`DATAMUNGE_CMAKE_ARGS`.

Use TinyCC for most C development builds and focused C checks. Switch to
Clang or GCC for debugging, performance measurements, and C++ wrapper
verification. Group full C++ builds and test runs at occasional batch
checkpoints, and fix any wrapper failures at the checkpoint. For performance
comparisons, use the same optimization settings and compiler on both builds.

Use the explicit C debug and release recipes to build with Clang or GCC.
Debug and release outputs go under `build/debug/c` and `build/release/c`,
respectively. The test recipes accept the same C compiler names. Under Nix,
tests default to Clang for C and use `CXX` for the C++ compiler.

| Purpose | Clang | GCC |
| --- | --- | --- |
| Test | `just test clang` | `just test gcc` |
| Build with debug symbols | `just build-c-debug clang` | `just build-c-debug gcc` |
| Build an optimized release | `just build-c-release clang` | `just build-c-release gcc` |

Native recipes use Ninja, ccache and mold
when available, with Make, direct compilation and the platform linker as
fallbacks. They use up to 32 jobs for Release or 20 for Debug.
Set `CMAKE_GENERATOR`, `CMAKE_C_COMPILER_LAUNCHER`,
`CMAKE_CXX_COMPILER_LAUNCHER` or `CMAKE_LINKER_TYPE` to change those choices.
Set a launcher to an empty string to disable it.
TinyCC uses its own linker and skips ccache by default. Its Ninja
development builds run Ninja directly after configuration. They use up to
12 jobs when the source tree is on a Linux FUSE block filesystem such as the
NTFS checkout, and up to 28 jobs elsewhere. Unity builds are off by default.
Some C files use identical file-local names. Compiling files separately lets
Ninja rebuild only the affected objects after an edit. Set `JOBS` to override
the limit. On Linux, TinyCC's Ninja build checks C source directory
timestamps and re-runs CMake when the list of C source files changes. An
editor save that replaces a file by rename refreshes that list and recompiles
the edited source without re-running CMake.
Choose a recursive source scan with
`DATAMUNGE_CMAKE_ARGS='-DDATAMUNGE_C_TRACK_SOURCE_DIRECTORIES=OFF'`
when tooling restores those timestamps after changing the source tree.

```sh
just JOBS=8 build
CC=gcc just build-c
CMAKE_BUILD_PARALLEL_LEVEL=8 just test
DATAMUNGE_BUILD_PROFILE=baseline just build
DATAMUNGE_BUILD_PROFILE=cold just rebuild
DATAMUNGE_CMAKE_ARGS='-DDATAMUNGE_ENABLE_ARROW=ON' just build-cpp
DATAMUNGE_BUILD_TIMINGS=1 just build
```

The baseline uses Unix Makefiles, the selected compiler, the standard linker, empty
compiler launchers and at most 20 jobs. Explicit compiler names and paths
take precedence. The `cold` profile selects available Ninja and mold, skips
the compiler cache, and enables the private C++ precompiled header for Linux
Release builds. To control it explicitly, pass
`-DDATAMUNGE_PRECOMPILE_HEADERS=ON` or `OFF` in `DATAMUNGE_CMAKE_ARGS`. Set
`DATAMUNGE_BUILD_ROOT` to use a separate build directory. On a slow checkout
filesystem, placing that directory on a faster local filesystem can reduce
both full and incremental build time. Use the same directory for each build
so Ninja can reuse the objects and dependency information. Keeping the
checkout on a fast filesystem also reduces iteration times. See the
[build audit](docs/build-time-plan.md#current-c-only-audit) for measurements
across filesystem layouts, compilers, generators, and linkers.

```sh
# Choose a path on the faster volume.
export DATAMUNGE_BUILD_ROOT="${XDG_CACHE_HOME:-$HOME/.cache}/datamunge/build"
just build
just bench-build-c --repeat-short 5 --cases clean noop c header link
```

The C benchmark runs the development recipes in disposable trees and
checks the shared library with a native C executable after each build.
Add `atomic-c` to `--cases` to measure an editor save that replaces a
file by rename.
Use `--cache --cases rebuild` to measure a full rebuild with a primed
compiler cache. The `clean` case runs `just clean-build` with cache hits
disabled.
The benchmark saves per-run timings,
compile and link counts, compiler flags, generator, linker setting, unity
setting, source tracking mode, and job count. Check `link-command.txt` for the
generated link command with Ninja or Make. The editor database scan skips CMake internals
and disposable benchmark trees under the build root.

To use a persistent build directory on the faster volume in a
direnv-managed checkout, put the `DATAMUNGE_BUILD_ROOT` export above in
`.envrc.local`. Use `--build-output` to measure the effect on your machine
while keeping the disposable source tree on the same volume.

```sh
just bench-build-c --output build/build-timing \
  --build-output "${XDG_CACHE_HOME:-$HOME/.cache}/datamunge/bench" --repeat-short 5
```

ccache uses its normal per-user cache, which can be relocated with `CCACHE_DIR`.
The benchmark uses disposable trees and its own cache. To time the complete
Nix recipe, run the following command.

```sh
just bench-build --recipe --generator Ninja --jobs 32 --cache \
  --cases warm noop c cpp header link -- -DCMAKE_LINKER_TYPE=MOLD
```

The [build-time study and reproduction commands](docs/build-time-plan.md)
describe the feature profiles and measured trade-offs.

## Code Style

Use Doxygen comments on maintained C/C++ definitions, including private helpers,
enum values, fields, constants, and static state. Describe behavior, constraints,
ownership, and errors where relevant; put comments at declarations so symbol
help can display them. Preserve generated documentation through its headers or
generators rather than editing generated wrappers.

`just docs` uses the `cpp` Nix shell so executable reports get matching installed
headers and library; Nix builds that library if necessary. The `cpp-tools` shell
and `just docs-audit` remain independent of an installed core. `just docs-audit` reports
missing documentation, and `just docs-audit --check --path include/path.hpp`
checks a finished batch. See the [documentation completion plan](docs/documentation-plan.md)
for the checklist, scope, and verification requirements.
Completed source batches are listed in `docs/documented-paths.txt` and enforced
by CI with `python3 scripts/check_documentation.py --check --completed` after
fresh XML generation.
`just docs-hover` verifies representative descriptions through clangd at their
definitions, and `just test-docs` tests the auditor against real Doxygen output.

The repository's [documentation maintenance skill](skills/maintain-docs/SKILL.md)
and [library development skill](skills/change-library/SKILL.md) describe the
repeatable workflow for future changes. Keep contracts current in the same patch
as the symbols they describe.
