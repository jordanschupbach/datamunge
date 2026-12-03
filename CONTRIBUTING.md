# Contributing to the Project

Thank you for your interest in contributing to this project! We welcome
contributions from everyone. Here are some guidelines to help you get started:

## Getting Started

The dev cycle is triven by the command runner `just` (basically just make). Look at the justfile
to see the available commands. You can run `just` to see a list of all tasks.

A nixos environment is used to lock down the dev environment. You can use `nix
develop` to enter or alternatively there is a .envrc file to automatically
enable the environment when you enter the directory using direnv.

to run the tests, you simply run:

```bash
just test
```

## Native build times

Run `just build` for the Release core and `just test` for the Debug build and
CTest suite. Both reuse their CMake trees. Use `just rebuild` to clean and
rebuild every core target while retaining the compiler cache. A change of
compiler or generator can select a separate tree under `build/` or
`build/debug/tests/`. Each directory's `.native-directory` file gives the
active relative path.
The repository-level `compile_commands.json` includes the active tree first
and is refreshed when a compilation database changes.

In the default and `cpp-tools` Nix shells on Linux, the native recipe uses
the stdenv compiler (GCC on this host), Ninja, ccache and mold. If a tool is
missing, the recipe falls back to Make, direct compilation or the platform
linker, respectively. The recipe uses the available CPUs, up to 32 for
Release or 20 for Debug. On this 60 GiB machine the GCC Debug build reached
47 GiB at 20 jobs. To change one setting,
set `CMAKE_GENERATOR`, `CC` and `CXX`, `CMAKE_C_COMPILER_LAUNCHER`,
`CMAKE_CXX_COMPILER_LAUNCHER`, or `CMAKE_LINKER_TYPE`. Set a launcher to an
empty string to disable it. The following commands show common combinations.

```sh
just JOBS=8 build
CMAKE_BUILD_PARALLEL_LEVEL=8 just test
DATAMUNGE_BUILD_PROFILE=baseline just build
DATAMUNGE_BUILD_PROFILE=cold just rebuild
DATAMUNGE_CMAKE_ARGS='-DDATAMUNGE_ENABLE_ARROW=ON' just build
DATAMUNGE_BUILD_TIMINGS=1 just build
```

The baseline uses Unix Makefiles, the Nix stdenv compiler and linker, empty
compiler launchers and at most 20 jobs. Explicit compiler names and paths
take precedence. The `cold` profile selects available Ninja and mold, skips
the compiler cache, and enables the private C++ precompiled header for Linux
Release builds. To control it explicitly, pass
`-DDATAMUNGE_PRECOMPILE_HEADERS=ON` or `OFF` in `DATAMUNGE_CMAKE_ARGS`. Set
`DATAMUNGE_BUILD_ROOT` to use a separate build directory. ccache uses its
normal per-user cache, which can be relocated with `CCACHE_DIR`.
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
