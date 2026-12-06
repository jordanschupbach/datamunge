# Faster datamunge builds on Nix

## TinyCC development builds

The C-only `just build` workflow uses Ninja and TinyCC's built-in linker
when TinyCC is available and no compiler is explicitly selected. It skips
ccache and unity builds, and tracks source and system headers through compiler
dependency files. CMake configures the tree and regenerates it when source
files are added or removed. The development recipe invokes Ninja directly
for both the incremental build and the clean step.

On native Windows, `just build`, `just build-c`, `just rebuild`, and
`just clean-build` try TinyCC first. If it is absent or configuration or
compilation fails, the driver loads the installed x64 Visual Studio Build
Tools environment and retries with MSVC in a separate CMake tree. A small
compile/run probe first checks the project's software atomics, Windows SDK
adapter, and math runtime; an incompatible package is skipped with a
single diagnostic instead of starting a build known to fail. Install
the Visual Studio C++ build tools workload for this fallback; a developer
PowerShell prompt is not required. `direnv reload` installs the project-pinned
TinyCC 0.9.28rc snapshot (`79ba990875c3c316f8cd06672896063e38f40887`) into
the ignored `.shly` store. Its source archive is SHA-256 verified; MSVC
bootstraps the compiler once. The installer derives import definitions from
the host's kernel32, advapi32 and UCRT DLLs without redistributing those DLLs.
This package and the private SDK/CRT adapters allow the C core to build with
TinyCC on x64 Windows 10/11. Unexpected build failures still show the full
compiler diagnostics before fallback.

Windows TinyCC uses the private `base/platform/atomic.h` software backend,
which implements the C11 subset used by the core under one shared lock.
Every operation is sequentially consistent, including requests for weaker
ordering; compare/exchange updates the expected value on failure and integer
fetch operations wrap modulo their width. The backend is not lock-free and
may slow workloads with heavy concurrent reference counting or work claiming.
Other compilers retain native atomics. GCC/Clang can exercise the same backend
with `-DDATAMUNGE_FORCE_SOFTWARE_ATOMICS=ON`. The legacy 2017 TinyCC package
is insufficient even with software atomics because of unrelated compiler bugs.

Explicit selections (`CC`, `--cc`, `-DCMAKE_C_COMPILER=...`, or a toolchain
file) disable automatic fallback. Debug and Release compiler-specific recipes
also retain their selected compiler. `clean-build` cleans the selected build
outputs and disables the compiler cache for both attempts.

### Current C-only audit

The December 5, 2026 audit measured 1,355 C translation units on a
Ryzen 9 9955HX with TinyCC 0.9.27, Ninja 1.13.2, and CMake 4.1.2.
Both layouts used ext4 for build output. The default used 12 jobs with
NTFS sources and 28 with ext4 sources. Timings include the `just` recipe
inside an active Nix tools shell. Repeated cases report five-run medians.

| Operation | NTFS sources | ext4 sources |
| --- | ---: | ---: |
| First build including configure (one run) | 1.859 s | 0.908 s |
| Clean rebuild | 1.752 s | 0.595 s |
| No changes | 0.192 s | 0.049 s |
| In-place edit to one C source | 0.355 s | 0.109 s |
| Atomic replacement of one C source | 0.372 s | 0.124 s |
| Common C header edit | 1.802 s | 0.698 s |
| Relink only | 0.225 s | 0.105 s |

Keeping both source and build output on NTFS took 3.780 s for a clean
rebuild, 0.290 s for a no-op, and 0.304 s after a one-file edit, over
three runs each. With NTFS sources and ext4 output, recursive CMake glob
verification took 0.425 s on a no-op and 0.427 s after an atomic save
over three runs each. Ninja's directory timestamp tracking was faster
in both cases.

Each clean rebuild compiled all 1,355 C files and linked once. The
no-op built zero targets, each source edit compiled one object and
linked once, and the common header edit rebuilt 1,329 objects. A native
C probe checked the value returned by the library after every source edit.
The generated cache selected TinyCC, Ninja, separate translation units,
and an empty compiler launcher for the C-only build.

| Toolchain with ext4 source and output | Clean rebuild | No changes | One C source edit |
| --- | ---: | ---: | ---: |
| TinyCC with Ninja | 0.595 s | 0.049 s | 0.109 s |
| TinyCC with Unix Makefiles | 1.780 s | 0.245 s | 0.305 s |
| Clang 21.1.8 with Ninja and mold | 3.674 s | 0.068 s | 0.284 s |
| GCC 15.2.0 with Ninja and mold | 4.664 s | 0.068 s | 0.246 s |

The alternatives ran three times each. The TinyCC Make trial used 24 jobs,
and Clang and GCC used 32 jobs with `-O0 -DNDEBUG -Wno-cpp`.
TinyCC used `-DNDEBUG`. A primed TinyCC cache took 0.516 s for
`just rebuild` and 0.115 s for a one-file edit, over five runs each.
The cached rebuild recorded 1,355 hits per run.

The link execution trace showed a single TinyCC process. Over 11
interleaved runs on the same object files, TinyCC linked in 45 ms and
Clang driving mold linked in 162 ms. Both passed the native probe.
GNU BFD rejected overlapping unwind entries, and LLD rejected relocations
in TinyCC's position-independent objects. A two-source unity batch failed
on duplicate file-local `no_memory` definitions in the statistics sources.
Separate translation units also keep isolated source edits to one compile
and one link.

Seven interleaved clean rebuilds per setting on ext4 gave medians of
1.052, 0.976, 0.917, 0.914, and 0.938 seconds at 16, 20, 24, 28, and
32 jobs respectively. The 24- and 28-job timings overlapped. On NTFS
with ext4 output, a five-run sweep favored 8 jobs, and a follow-up with
nine paired runs favored 12 jobs in eight pairs. The follow-up medians
were 1.553 s at 8 jobs and 1.519 s at 12. The build uses caps of 12 jobs
for NTFS sources and 28 jobs for ext4 sources.

The checkout's `just clean-build` rebuilt 1,355 objects in the build
tree. The next `just build` had no work, and `just test-rebot-manifest`
verified the DevArm revision and all 48 asset fingerprints. The shared
library depended on C runtime libraries. An isolated source tree also
picked up a new C file, compiled it after a rename, and removed its
symbol after deleting the file.

Run these commands inside `nix develop .#c-tools` from the NTFS checkout
to benchmark both source layouts with local build output.

```sh
just bench-build-c --output build/c-audit --build-output /tmp/datamunge-c-audit \
  --repeat-short 5 --cases clean noop c atomic-c header link
just bench-build-c --output /tmp/datamunge-c-audit --repeat-short 5 \
  --cases clean noop c atomic-c header link
```

### Earlier 1,353-source audit

The December 5, 2026 refresh measured 1,353 C translation units on a
Ryzen 9 9955HX running TinyCC 0.9.27, Ninja 1.13.2, and CMake 4.1.2.
Both layouts wrote build output to ext4. The default used 12 jobs with
NTFS sources and 28 with ext4 sources. Times include the `just` recipe,
with the Nix tools shell already active. Repeated cases show the median
of five runs with warm filesystem caches.

| Operation | NTFS sources | ext4 sources |
| --- | ---: | ---: |
| First build including configure (one run) | 2.035 s | 0.869 s |
| Clean rebuild | 1.896 s | 0.667 s |
| No changes | 0.137 s | 0.051 s |
| In-place edit to one C source | 0.197 s | 0.101 s |
| Atomic replacement of one C source | 0.240 s | 0.130 s |
| Common C header edit | 1.822 s | 0.695 s |
| Relink only | 0.201 s | 0.101 s |

Every clean build compiled 1,353 objects and linked once. Each source edit
compiled one object and relinked once. A native C executable verified that
the new library returned the edited value. The header edit rebuilt 1,327
objects, and the no-op compiled and linked zero targets. The regular
checkout also passed `just clean-build` followed by a no-op `just build`.
Its build cache showed TinyCC, Ninja, C++ disabled, an empty compiler
launcher, and unity disabled. The library's ELF dependencies were all C
runtime libraries, and all objects were in the build tree. The native
DevArm manifest check verified all 48 asset fingerprints.

| Toolchain with ext4 source and output | Clean rebuild | No changes | One C source edit |
| --- | ---: | ---: | ---: |
| TinyCC with Ninja | 0.667 s | 0.051 s | 0.101 s |
| TinyCC with Unix Makefiles | 1.573 s | 0.246 s | 0.331 s |
| Clang 21.1.8 with Ninja and mold | 4.089 s | 0.070 s | 0.284 s |
| GCC 15.2.0 with Ninja and mold | 6.689 s | 0.065 s | 0.275 s |

The alternatives each used 28 jobs and three runs per case. Clang and
GCC used `-O0 -DNDEBUG -Wno-cpp` to measure development build times.
TinyCC used `-DNDEBUG`. With a primed TinyCC compiler cache, five runs
gave a 0.729 s full rebuild and a 0.116 s one-file edit on ext4.

The shared-library link trace showed a single TinyCC process. On the same
objects, TinyCC linked in 48 ms and Clang driving mold linked in 172 ms
over 11 interleaved runs each. Both passed the native probe. GNU BFD rejected
overlapping unwind records, and LLD rejected relocations from TinyCC's
position-independent objects. A two-source CMake unity batch failed on a
duplicate file-local `no_memory` definition in the statistics code.

On NTFS with ext4 output, five interleaved clean rebuilds per setting
gave 2.011, 1.912, 1.940, and 2.088 seconds at 8, 12, 16, and 24 jobs.
On ext4, the corresponding medians at 20, 24, 28, and 32 jobs were 0.694,
0.651, 0.719, and 0.727 seconds. A follow-up of 11 interleaved runs each
gave 0.636 seconds at 24 jobs and 0.650 at 28, with overlapping ranges.
The development caps remain 12 on Linux FUSE block filesystems and 28
elsewhere. On NTFS, using recursive glob verification instead of Ninja
directory tracking took 0.360 seconds for a no-op and 0.439 seconds for
an atomic edit, over three runs each.

Inside `nix develop .#c-tools`, run both layouts from the NTFS checkout.

```sh
just bench-build-c --output build/c-audit --build-output /tmp/datamunge-c-audit \
  --repeat-short 5 --cases clean noop c atomic-c header link
just bench-build-c --output /tmp/datamunge-c-audit --repeat-short 5 \
  --cases clean noop c atomic-c header link
```

### Earlier 1,348-source audit

The earlier December 5, 2026 run measured 1,348 C translation units on a
Ryzen 9 9955HX using TinyCC 0.9.27, Ninja 1.13.2, and CMake 4.1.2.
Build output was on ext4 in both cases. The NTFS source snapshot used the
12-job default and the ext4 snapshot used the 28-job default. Timings
include the `just` recipe and exclude entering the Nix tools shell.
Repeated cases are medians of five runs with warm filesystem caches.

| Operation | NTFS sources | ext4 sources |
| --- | ---: | ---: |
| First build including configure (one run) | 1.972 s | 0.879 s |
| Clean rebuild | 1.782 s | 0.752 s |
| No changes | 0.133 s | 0.049 s |
| In-place edit to one C source | 0.205 s | 0.112 s |
| Atomic replacement of one C source | 0.226 s | 0.131 s |
| Common C header edit | 1.767 s | 0.725 s |
| Relink only | 0.268 s | 0.108 s |

Every clean build compiled 1,348 objects and linked once. Each source edit
compiled one object, linked once, and passed a native C probe that checks the
edited value. The header edit recompiled 1,322 objects. The no-op compiled and
linked zero targets.

| Toolchain with ext4 source and output | Clean rebuild | No changes | One C source edit |
| --- | ---: | ---: | ---: |
| TinyCC with Ninja | 0.752 s | 0.049 s | 0.112 s |
| TinyCC with Unix Makefiles | 1.867 s | 0.240 s | 0.331 s |
| Clang 21.1.8 with Ninja and mold | 4.959 s | 0.072 s | 0.315 s |
| GCC 15.2.0 with Ninja and mold | 7.425 s | 0.070 s | 0.283 s |

Each alternative used 28 jobs and three runs per case. Clang and GCC used
`-O0 -DNDEBUG -Wno-cpp` for the development timing comparison. TinyCC used
`-DNDEBUG`. All clean rebuilds ran with ccache disabled.

On ext4, a primed TinyCC compiler cache took 0.764 s for a full rebuild
and 0.122 s after a one-file edit, over three runs each. With NTFS sources
and ext4 output, the recursive CMake glob check took 0.398 s for a no-op
and 0.438 s for an atomic save, over three runs each. The default Ninja
directory timestamp check did the same work in 0.133 s and 0.226 s.

Tracing the generated shared-library link command showed a single TinyCC
process. Linking the same objects took 46 ms with TinyCC and 171 ms with
Clang driving mold, using seven interleaved runs per linker. Both outputs
passed a native C executable check. GNU BFD rejected overlapping unwind
records. A CMake unity build with batches of two failed on duplicate
file-local definitions, including `no_memory` in the statistics sources.

The interleaved job sweep on ext4 gave clean rebuild medians of 0.808,
0.761, 0.747, and 0.810 seconds at 20, 24, 28, and 32 jobs respectively.
On the NTFS checkout with its usual ext4 build output, the medians were
2.393, 2.113, 2.116, and 2.480 seconds at 8, 12, 16, and 24 jobs.
Each setting ran seven times. The measurements support the 12-job cap
for this NTFS checkout and the 28-job cap for ext4.

The regular checkout also passed `just clean-build`, a no-op `just build`,
and `just test-rebot-manifest`. The C build kept objects in the build tree
and the resulting library had no C++ runtime dependency. On the ext4
snapshot, adding a source in a new directory, renaming it, and removing
that directory all updated the built library.

Inside `nix develop .#c-tools`, these commands measure NTFS sources with
ext4 build output and then both trees on ext4.

```sh
just bench-build-c --output build/c-audit --build-output /tmp/datamunge-c-audit \
  --repeat-short 5 --cases clean noop c atomic-c header link
just bench-build-c --output /tmp/datamunge-c-audit --repeat-short 5 \
  --cases clean noop c atomic-c header link
```

### Earlier 1,342-source audit

The December 5, 2026 refresh measured 1,342 C translation units on a Linux
Ryzen 9 9955HX with TinyCC 0.9.27, Ninja 1.13.2 and CMake 4.1.2. Both
columns use ext4 build output. The NTFS snapshot used 12 jobs and the ext4
snapshot used 28. Timings include the `just` recipe and exclude entering the
tools shell. Repeated cases report seven-run medians with warm OS page caches.

| Operation | NTFS sources | ext4 sources |
| --- | ---: | ---: |
| First build including configure (one run) | 1.952 s | 0.891 s |
| Clean rebuild | 1.766 s | 0.747 s |
| No changes | 0.138 s | 0.050 s |
| In-place edit to one C source | 0.201 s | 0.112 s |
| Atomic replacement of one C source | 0.218 s | 0.130 s |
| Common C header edit | 1.723 s | 0.726 s |
| Relink only | 0.194 s | 0.111 s |

Each clean build recompiled all 1,342 objects and linked once. A source
edit recompiled one object, and a native C probe confirmed that the new
library returned the edited value. The header edit rebuilt 1,316 objects.
The no-op built zero objects and linked zero libraries. Objects were
written to the build tree, and the shared library had no C++ runtime
dependency. The source scanner detected a file added in a new
directory, a rename, and the removal of that directory. With the same
filesystem layout and recursive CMake glob verification enabled, five-run
medians on NTFS sources with ext4 output were 0.395 s for a no-op and 0.480 s
for an atomic save. Tracking source directory timestamps reduced those
medians to 0.138 s and 0.218 s. An earlier trial of `exec python3 -S` found
the same 48.5 ms no-op median as the existing Python invocation over 40
paired ext4 runs.

With both trees on NTFS, five-run medians were 3.954 s for a clean build,
0.220 s for a no-op, and 0.333 s for a one-file edit. The local direnv
configuration already places build output on ext4. An earlier tmpfs
trial found similar build times to ext4 output.

| Toolchain with ext4 source and output | Clean rebuild | No changes | One C source edit |
| --- | ---: | ---: | ---: |
| TinyCC with Ninja | 0.747 s | 0.050 s | 0.112 s |
| TinyCC with Unix Makefiles | 1.879 s | 0.245 s | 0.315 s |
| Clang 21.1.8 with Ninja and mold | 4.354 s | 0.069 s | 0.281 s |
| GCC 15.2.0 with Ninja and mold | 5.221 s | 0.071 s | 0.265 s |

The alternative toolchains ran three times each. TinyCC with Make used
24 jobs. Clang and GCC used 32 jobs and
`-O0 -DNDEBUG -Wno-cpp` with ccache disabled. TinyCC used `-DNDEBUG`
and linked in its own process. These figures measure build time.

Enabling ccache for TinyCC on ext4 gave a 0.727 s median for `just rebuild`
with 1,342 hits per run. At 24 jobs, editing one file took 0.116 s with the
cache and 0.109 s without it. Each edited file missed the cache. The opt-in
cache trial used five runs per case.

An execution trace of the linker showed a single TinyCC process. Relinking
identical objects took 50 ms with TinyCC and 178 ms with Clang driving mold,
reported as medians over 11 interleaved trials per linker. Both libraries
passed the native probe. BFD rejected overlapping unwind entries, and
LLD rejected TinyCC relocations. CMake unity batches of two failed on duplicate
file-local definitions in the statistics sources, including `no_memory`.
Keeping separate translation units also preserves one-object rebuilds
after an isolated source edit.

An interleaved sweep on the NTFS checkout with ext4 build output ran five
full rebuilds per job count. The medians for 8, 12, 16, and 24 jobs were
2.327, 2.105, 2.145, and 2.448 seconds. The cap on Linux FUSE block
filesystems is 12 jobs. With ext4 sources and output, the seven-run medians
for 20, 24, 28, and 32 jobs were 0.954, 0.907, 0.883, and 0.927 seconds.
Two earlier sweeps also gave the lowest median at 28 jobs. The default cap
outside Linux FUSE block filesystems is now 28 jobs, bounded by the CPU
affinity mask. Set `JOBS` to tune a specific checkout.

Run the measurements inside `nix develop .#c-tools`. The benchmark
places its source snapshot under `--output` and accepts a separate build
volume through `--build-output`.

```sh
just bench-build-c --output build/c-audit --build-output /tmp/datamunge-c-audit \
  --repeat-short 7 --cases clean noop c atomic-c header link
just bench-build-c --output /tmp/datamunge-c-audit --repeat-short 7 \
  --cases clean noop c atomic-c header link
```

### Earlier 1,315-source audit

The December 5, 2026 audit compiled 1,315 C objects with TinyCC 0.9.27,
Ninja 1.13.2 and CMake 4.1.2 on a Linux Ryzen 9 9955HX. Both configurations
used ext4 build output. The NTFS source snapshot used 12 jobs and the
ext4 source snapshot used 24 jobs. Repeated cases show medians from
seven runs with warm filesystem caches and the original source scanner.

| Operation | NTFS sources | ext4 sources |
| --- | ---: | ---: |
| First build including configure (one run) | 1.943 s | 0.922 s |
| Clean rebuild | 1.705 s | 0.754 s |
| No changes | 0.132 s | 0.049 s |
| In-place edit to one C source | 0.198 s | 0.113 s |
| Atomic replacement of one C source | 0.220 s | 0.126 s |
| Common C header edit | 1.676 s | 0.711 s |
| Relink only | 0.254 s | 0.108 s |

The no-change case performed zero compiles and zero links. Each source
edit rebuilt one object and relinked, and a native C probe confirmed
the edit reached the library. The header edit rebuilt 1,289 objects.
Full clean rebuilds rebuilt all 1,315 objects and linked once.

| Toolchain with ext4 source and output | Clean rebuild | One C source edit |
| --- | ---: | ---: |
| TinyCC with Ninja | 0.754 s | 0.113 s |
| TinyCC with Unix Makefiles | 2.133 s | 0.334 s |
| Clang 21.1.8 with Ninja and mold | 4.171 s | 0.319 s |
| GCC 15.2.0 with Ninja and mold | 6.617 s | 0.276 s |

The three alternative rows are three-run medians. Clang and GCC used
`-O0 -DNDEBUG -Wno-cpp` and 32 jobs. Clean rebuilds disabled compiler
cache hits. The Clang and GCC edit cases used the site's default ccache
launcher. Make used the default 32-job cap. TinyCC uses `-DNDEBUG` and its
integrated linker. With an
opt-in TinyCC compiler cache, the ext4 single-source edit took 120 ms,
and a fully cached rebuild took 709 ms across five runs.

A process trace of the shared-library command showed one TinyCC
process. In 11 interleaved trials using the same object files, the link
alone took 48 ms with TinyCC and 176 ms with Clang driving mold and
linking TinyCC's runtime archive. Both libraries passed the C probe.
BFD failed on overlapping unwind records, and LLD rejected relocations
emitted by TinyCC. A response file took 49 ms for the link and forcing
response files for compilation as well took 0.897 s for a clean rebuild.
CMake unity batches of two failed when two stats files defined the same
file-local `no_memory` helper.

Source discovery now collects the C files and their directories in one
traversal with GNU find. In 23 interleaved atomic-save runs per scanner,
the NTFS median dropped from 234 ms to 217 ms. The ext4 median was about
125 ms with either scanner. Both source layouts passed add, rename and
remove checks, and the fallback for find implementations without
`-printf` emitted the same source list and dependencies.

The job sweep used seven interleaved runs per job count. On NTFS,
12 and 16 jobs traded places across runs, and 24 jobs took longer.
On ext4, 24 and 28 jobs were within 30 ms of each other, with a slower
median at 32 jobs. The defaults remain 12 jobs on Linux FUSE block
filesystems and 24 elsewhere.

Run the benchmark from the C tools shell. Choose an output directory
on the volume whose source performance you want to measure. Add
`--build-output` to place the build tree on a separate volume.

```sh
nix develop .#c-tools
just bench-build-c --output build/build-audit --build-output /tmp/datamunge-build-audit \
  --repeat-short 7 --cases clean noop c atomic-c header link
just bench-build-c --output /tmp/datamunge-build-audit --repeat-short 7 \
  --cases clean noop c atomic-c header link
```

### Earlier 1,305-source audit

On December 5, 2026, `just clean-build` rebuilt all 1,305 C objects on a
Ryzen 9 9955HX using TinyCC 0.9.27 and Ninja 1.13.2. The tests used the
`c-tools` shell and warm filesystem caches. The NTFS checkout used
12 jobs and the ext4 checkout used 24. The NTFS-output medians are from
five runs, and the ext4-output medians are from seven. The working
checkout uses ext4 for build output through `DATAMUNGE_BUILD_ROOT`.

| Operation | NTFS source and output | NTFS source, ext4 output | ext4 source and output |
| --- | ---: | ---: | ---: |
| First build including configure | 3.848 s | 1.838 s | 0.885 s |
| Clean rebuild | 3.518 s | 1.676 s | 0.726 s |
| No changes | 0.202 s | 0.146 s | 0.048 s |
| In-place edit to one C source | 0.372 s | 0.187 s | 0.109 s |
| Atomic replacement of one C source | 0.350 s | 0.222 s | 0.125 s |
| Common C header edit | 4.844 s | 1.658 s | 0.704 s |
| Relink only | 0.313 s | 0.197 s | 0.104 s |

The no-change case compiled and linked nothing. Each source edit rebuilt
one object, and a native C executable verified the updated library. The
header edit rebuilt 1,279 dependent objects. The working checkout passed
`just test-rebot-manifest` for all 48 asset fingerprints. ELF dependencies
were system C libraries, and object files stayed in the build tree.

TinyCC's Ninja builds track source-directory timestamps on Linux.
In a previous five-run interleaved ext4 test per mode, tracking timestamps
reduced the no-change median from 66 to 53 ms and the in-place edit median
from 120 to 107 ms. An atomic save took 125 ms with timestamp tracking and
121 ms with the recursive scan. Clean rebuild medians were 0.872 s and
0.870 s, respectively. Switching an existing build tree to the new default
required configuration only. Adding a source in a new directory, renaming
it through direct Ninja, and removing it all updated the library.

The following medians compare the tools with both trees on ext4.
TinyCC with Ninja ran at 24 jobs for seven runs. The alternatives ran
at the driver-selected 32 jobs for three runs. Clang and
GCC used mold, `-O0 -DNDEBUG -Wno-cpp`, and
disabled compiler caching. TinyCC used the integrated linker and
`-DNDEBUG`. These timings measure build latency.

| Toolchain | Clean rebuild | One C source edit |
| --- | ---: | ---: |
| TinyCC 0.9.27 with Ninja | 0.726 s | 0.109 s |
| TinyCC 0.9.27 with Make | 1.825 s | 0.314 s |
| Clang 21.1.8 with Ninja | 4.233 s | 0.284 s |
| GCC 15.2.0 with Ninja | 4.966 s | 0.259 s |

An opt-in ccache trial with TinyCC and both trees on ext4 took 1.796 s
to configure and build into an empty cache, compared with 0.885 s for
direct compilation. A previously unseen single-source edit took 114 ms
with ccache and 109 ms without it. With every object cached, seven
`just rebuild` runs took 0.602 s median. The default favors fresh builds
and ordinary edits. Use `CMAKE_C_COMPILER_LAUNCHER=ccache just rebuild` for
the warm-cache case, or measure it in isolation with
`just bench-build-c --cache --repeat-short 7 --cases rebuild`.

The generated link command ran a single TinyCC process, as verified by
tracing process execution. On the same objects across seven interleaved
runs, the link alone took 47 ms with TinyCC and 171 ms with Clang driving
mold and linking TinyCC's runtime archive. Both libraries passed a C
load-and-call check. GNU BFD failed on overlapping unwind records and
LLD rejected relocations in the TinyCC objects. CMake unity batches
of two hit duplicate file-local definitions, including `no_memory` in
the stats sources.

Five interleaved `just clean-build` runs per job count on the working
NTFS checkout reused the same ext4 output tree.

| Jobs | 8 | 10 | 12 | 14 | 16 | 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Median | 1.525 s | 1.467 s | 1.455 s | 1.448 s | 1.492 s | 1.739 s |

The 7 ms gap between 12 and 14 jobs falls within run-to-run variation.
Earlier ext4 sweeps also put 24 and 28 jobs close together. The defaults
are 12 jobs on Linux FUSE block filesystems and 24 elsewhere. Use
`just JOBS=28 clean-build` to override the cap on a specific workstation.

Run these commands from the C tools shell with `/tmp` on ext4 and the
checkout on the filesystem being measured.

```sh
just bench-build-c --output build/build-audit --build-output /tmp/datamunge-build-audit \
  --repeat-short 7 --cases clean noop c atomic-c header link
just bench-build-c --output /tmp/datamunge-build-audit --repeat-short 7 \
  --cases clean noop c atomic-c header link
```

### Earlier 1,281-source audit

The C-only recipes built 1,281 sources on a Linux Ryzen 9 9955HX using
TinyCC 0.9.27 and Ninja 1.13.2. The measurements run through `just` from
an active `c-tools` shell with warm filesystem caches. The table shows
seven-run medians with FUSE-mounted NTFS source at 12 jobs and five-run
medians with ext4 source at 24 jobs. Both used ext4 for build output.

| Operation | NTFS source | ext4 source |
| --- | ---: | ---: |
| Clean rebuild | 1.682 s | 0.725 s |
| No changes | 0.142 s | 0.059 s |
| In-place edit to one C source | 0.199 s | 0.118 s |
| Atomic replacement of one C source | 0.364 s | 0.114 s |
| Common C header edit | 1.592 s | 0.698 s |
| Relink only | 0.189 s | 0.115 s |

The no-change case compiled and linked nothing. Both leaf edit cases
compiled one object, and the benchmark ran a C executable to verify each
edited library. The header edit rebuilt 1,255 objects. The relink-only case
compiled zero objects. Each build that changed the library linked once.
On the working checkout, `just clean-build` compiled all 1,281 objects,
`just test-rebot-manifest` verified all 48 asset fingerprints, and ELF
dependency inspection confirmed that `libdatamunge_c.so` needs only system
C libraries.

Atomic saves on NTFS can trigger CMake regeneration. When CMake refreshes
the timestamp on an identical compilation database, the build driver
now preserves the published editor database. In 21 interleaved runs per
version with a 3.3 MB database on this checkout, that step fell from 20.1 ms
to 4.5 ms.

With 24 jobs and both trees on ext4, the other compiler and generator
configurations gave the following medians. The alternatives used three
runs each. GCC and Clang used mold, disabled ccache, and compiled at
`-O0 -DNDEBUG -Wno-cpp`.

| Toolchain | Clean rebuild | One C source edit |
| --- | ---: | ---: |
| TinyCC 0.9.27 with Ninja | 0.725 s | 0.118 s |
| TinyCC 0.9.27 with Make | 1.811 s | 0.313 s |
| Clang 21.1.8 with Ninja | 4.847 s | 0.279 s |
| GCC 15.2.0 with Ninja | 5.805 s | 0.251 s |

A process trace of the generated link command showed TinyCC linking in its
own process. The link command took 68 ms with TinyCC and 171 ms with Clang
driving mold on the same objects, as measured over nine interleaved runs.
Earlier attempts with GNU BFD and LLD failed on TinyCC unwind records and
relocations, respectively. CMake unity batches of two failed on duplicate
file-local definitions such as `no_memory` in the stats sources. Separate
compilation limits a leaf edit to one object.

On NTFS, seven interleaved runs through `just clean-build` gave medians
of 1.741, 1.658, 1.666, and 1.862 s at 8, 12, 16, and 24 jobs. An
earlier ext4 sweep timed Ninja directly in five interleaved rounds.
At 16, 24, and 32 jobs the medians were 0.776, 0.687, and 0.716 s.
Both build trees used ext4. A finer ext4 sweep put 28 jobs ahead
of 24 in direct Ninja timings. In nine interleaved runs through
`just clean-build`, 24, 28, 30, and 32 jobs took 0.720, 0.715, 0.717, and
0.773 s. The 5 ms difference between 24 and 28 jobs fell within run-to-run
variation, so the more conservative 24-job cap remains the default.

An interleaved experiment combined the two NTFS source-discovery walks
into one. Over 12 runs per version, Ninja regeneration took 223 ms with
two walks and 222 ms with one. The default retains the existing scan.

On NTFS with ext4 output, a separate five-run benchmark compared directory
timestamps with the recursive source scan. An atomic replacement triggered
CMake regeneration in directory timestamp mode. Both edit cases still
compiled one object and linked once, and the C probe saw the newly built code.

| Operation | Directory timestamps | Recursive scan |
| --- | ---: | ---: |
| No changes | 0.189 s | 0.372 s |
| In-place edit to one C source | 0.186 s | 0.413 s |
| Atomic replacement of one C source | 0.314 s | 0.479 s |

Run the same cases from the C tools shell. Place the results directory on
the source filesystem you want to measure and use an ext4 build directory
for both runs.

```sh
just bench-build-c --output build/build-audit --build-output /tmp/datamunge-build-audit \
  --repeat-short 5 --cases clean noop c atomic-c header link
just bench-build-c --output /tmp/datamunge-build-audit --repeat-short 5 \
  --cases clean noop c atomic-c header link
```

### Source discovery on NTFS

The TinyCC/Ninja dev recipe uses source directory timestamps on Linux FUSE
block filesystems. When an entry changes, Ninja reruns CMake, which uses
`find` to discover the current C sources and directories. Compiler depfiles
still select the objects to rebuild after source and header edits.

The checkout built 1,260 C objects with TinyCC 0.9.27 and Ninja 1.13.2 on a
Linux Ryzen 9 9955HX. With the source on FUSE-mounted NTFS and the build tree
on ext4, these recipe medians used 12 jobs and four interleaved runs per mode.

| Operation | Recursive scan | Directory timestamps |
| --- | ---: | ---: |
| Full recompile | 1.753 s | 1.673 s |
| No changes | 0.348 s | 0.190 s |
| In-place edit to one C source | 0.508 s | 0.239 s |
| Atomic replacement of one C source | 0.404 s | 0.354 s |

An atomic save changes the source directory timestamp and triggers CMake
regeneration. It still builds just the edited object. Separate checks added
a C file inside a new nested directory, renamed it, atomically replaced its
contents, and removed the directory. They verified the build through both
`just build` and direct Ninja invocations, including calling the changed
function from a C executable.

In a separate seven-run check of the default with NTFS sources and ext4
output, clean builds took 1.631 s, no-op builds 0.130 s, and single-source
edits 0.179 s. The common-header edit rebuilt all 1,234 dependent objects in
1.562 s. Relinking without recompiling took 0.179 s. Each build that changed
the library linked once.

With both source and build trees on ext4 at 24 jobs, the clean-build medians
were 0.714 s with TinyCC and Ninja, 1.729 s with TinyCC and Make, 4.747 s with
Clang 21.1.8 and Ninja, and 5.818 s with GCC 15.2 and Ninja. The TinyCC/Ninja
result used five runs. The others used three runs. Clang and GCC used mold,
disabled ccache, and `-O0 -DNDEBUG -Wno-cpp`. A link-only process trace showed
TinyCC running its integrated linker. Across nine interleaved runs on the
same objects, that command took 42 ms versus 159 ms for Clang driving mold.
Unity batches of two failed on duplicate file-local symbols, including
`maxd`. The development recipe compiles C sources separately.

The defaults led the four-run interleaved job sweeps. With NTFS sources
and ext4 output, 8, 12, and 16 jobs gave medians of 1.700, 1.582, and
1.638 s. With both trees on ext4, 16, 24, and 32 jobs gave 0.814,
0.718, and 0.770 s.

Use `just bench-build-c` in `nix develop .#c-tools` to reproduce the timings.
On NTFS, run the command once with its defaults and again with
`-- -DDATAMUNGE_C_TRACK_SOURCE_DIRECTORIES=OFF` to compare source tracking
modes. Pass `--build-output /tmp/datamunge-bench` to place only the build
output on ext4 when `/tmp` is on that filesystem.

### Previous filesystem and toolchain audit

TinyCC 0.9.27 and Ninja 1.13.2 compiled 1,253 C objects on a Linux Ryzen 9
9955HX. The table reports end-to-end medians through `just` with warm
filesystem caches. The default used 12 jobs for sources on FUSE-mounted
NTFS and 24 jobs for sources on ext4 or tmpfs.

| Operation | Source and output on NTFS | NTFS source, ext4 output | Source and output on ext4 | Source and output on tmpfs |
| --- | ---: | ---: | ---: | ---: |
| Full recompile | 3.765 s | 1.775 s | 0.704 s | 0.707 s |
| No changes | 0.380 s | 0.323 s | 0.060 s | 0.061 s |
| One C source edited | 0.498 s | 0.380 s | 0.114 s | 0.114 s |
| Common C header edited | 4.898 s | 1.770 s | 0.680 s | 0.686 s |
| Relink only | 0.478 s | 0.375 s | 0.111 s | 0.111 s |

The NTFS source configurations used five runs per case. The other two used
seven. Moving just the output from ext4 to tmpfs with the source on NTFS
gave a 1.795 s clean-build median over seven runs. Keeping both the
checkout and build output on ext4 gave nearly the same results as tmpfs
and allows both to persist. The no-change case still scans the source tree
for added and removed files and checks dependency timestamps.

The benchmark confirmed that a leaf edit compiled one C object and a shared
header edit compiled 1,227 dependent objects. Each edit linked once, and a
native executable checked the library's changed return value after each leaf
edit. The relink case compiled zero objects, and the no-change case ran zero
compiles and links. The working checkout also passed `just test-rebot-manifest`
after a full clean build. All objects stayed in the selected build tree.

The generator and compiler comparisons used source and output on ext4 and
24 jobs. The TinyCC and Ninja row is from the seven-run benchmark above.
The other rows used three runs per case. Clang 21.1.8 and GCC 15.2.0 used
mold, `-O0 -DNDEBUG`, and disabled ccache. TinyCC used `-DNDEBUG`.

| Toolchain | Full recompile | One C source edited |
| --- | ---: | ---: |
| TinyCC and Ninja | 0.704 s | 0.114 s |
| TinyCC and Make | 1.723 s | 0.294 s |
| Clang and Ninja | 4.703 s | 0.273 s |
| GCC and Ninja | 5.785 s | 0.248 s |

Tracing the shared-library link confirmed that TinyCC invokes its integrated
linker in the compiler process. The median link command took 41 ms with
TinyCC and 159 ms with Clang driving mold on the same objects over nine
interleaved runs. These times exclude Ninja's dependency checks.
CMake unity batches of two failed on duplicate file-local names, including
`compare_ld` and `no_memory`. Separate compilation also lets Ninja limit a
single-source edit to one object.

A shuffled sweep covered 8, 12, 16, 24, and 32 jobs, with five clean
rebuilds per setting. With NTFS source and ext4 output, the sweep favored
8 jobs, but a six-run alternating comparison favored 12 jobs (2.015 s
versus 2.125 s). On ext4, the sweep favored 32 jobs, but six alternating
runs at 24 and 32 jobs were within 4 ms (0.849 s and 0.845 s). The defaults
remain 12 for NTFS source and 24 for ext4 source.

Run the placement comparison from `nix develop .#c-tools` on the NTFS
checkout. The first command puts only the build tree on ext4. The second
puts both the disposable source snapshot and the build tree there.

```sh
just bench-build-c --output build/build-timing --build-output /tmp/datamunge-bench --repeat-short 5
just bench-build-c --output /tmp/datamunge-bench --repeat-short 7
```

### Earlier default C-only measurements

The checkout built 1,248 C objects. These are wall-clock medians
of five runs per case on a Linux Ryzen 9 9955HX with warm filesystem
caches. The recipe selected 12 jobs with the source on FUSE-mounted
NTFS and 24 with the source on ext4. All runs used TinyCC 0.9.27 and Ninja
1.13.2.

| Operation | Source and build on NTFS | NTFS source, ext4 build | Source and build on ext4 |
| --- | ---: | ---: | ---: |
| Full recompile | 3.588 s | 1.943 s | 0.689 s |
| No-op | 0.478 s | 0.327 s | 0.065 s |
| One C source edit | 0.526 s | 0.399 s | 0.119 s |
| Common header edit | 3.365 s | 1.934 s | 0.719 s |
| Relink | 0.481 s | 0.446 s | 0.116 s |

One source edit compiled one object and linked once. Editing the common
header recompiled 1,222 dependent objects. The relink compiled zero
objects, and the no-op had zero compiles and links. The benchmark checked
the changed library with a native C executable after each source edit.
A separate shuffled sweep of 8, 12, 16, 24, and 32 jobs put the lowest
clean-build median at 12 jobs on NTFS and 24 on ext4 (five runs per setting).
Unity batches of two failed on duplicate file-local definitions.

With source and output on ext4 and 24 Ninja jobs, the same checkout took
4.659 s to recompile with Clang 21.1.8 and 5.570 s with GCC 15.2.0. A
single-source edit took 0.273 s and 0.246 s, respectively. These are medians
of three runs with mold, caching disabled, and `-O0 -DNDEBUG`.
The comparison passed `-Wno-cpp` to those two compilers to suppress the
Nix toolchain's `_FORTIFY_SOURCE` warning at `-O0`.

An execution trace of the shared-library link showed a single TinyCC
process. On ext4 its median was 49 ms over seven runs. GCC driving mold
linked the same TinyCC objects in 161 ms. GNU BFD failed on overlapping
unwind records and LLD rejected relocations in those objects. These figures
time the linker command alone.

### Comparison at a fixed job count

The checkout had 1,242 C sources. On a Linux Ryzen 9 9955HX, these are
wall-clock medians of five runs per case through `just`, with warm filesystem
caches. All three columns use TinyCC 0.9.27, Ninja 1.13.2, CMake 4.1.2 and
24 jobs to isolate the effect of build placement. The NTFS volume uses FUSE.

| Operation | Source and build on NTFS | NTFS source, ext4 build | Source and build on ext4 |
| --- | ---: | ---: | ---: |
| Full recompile (1,242 objects) | 4.178 s | 2.312 s | 0.593 s |
| No-op (zero compiles or links) | 0.409 s | 0.423 s | 0.061 s |
| One source edit (one compile and link) | 0.659 s | 0.459 s | 0.105 s |
| Common header edit (1,216 objects) | 4.000 s | 2.132 s | 0.548 s |
| Relink (zero compiles) | 0.565 s | 0.402 s | 0.104 s |

The benchmark ran a C executable after each source edit to check that the
new shared library contained the change. In a separate sweep, the same
snapshots were rebuilt in shuffled order five times per job count and placement.

| Ninja jobs | Source and build on NTFS | NTFS source, ext4 build | Source and build on ext4 |
| ---: | ---: | ---: | ---: |
| 12 | 3.260 s | 1.895 s | 0.628 s |
| 16 | 3.462 s | 1.899 s | 0.577 s |
| 24 | 3.354 s | 1.904 s | 0.547 s |
| 32 | 3.464 s | 2.178 s | 0.667 s |

The dev recipe now caps default Ninja parallelism at 12 for TinyCC when
the source tree resides on a Linux FUSE block filesystem and 24 elsewhere.
`just JOBS=16 clean-build` overrides the cap. At 16 jobs with source and
output on ext4, Make took 1.385 s over three runs.
With the same 1,242 objects on ext4, TinyCC's integrated linker took 37 ms
versus 129 ms for GCC driving mold over seven runs. An execution trace
showed a single TinyCC process. GNU BFD and LLD rejected those same objects.
CMake unity batches of two failed when two C files defined the same private
`no_memory` function.

At 24 jobs on ext4 with compiler caching disabled, Clang 21.1.8 and GCC
15.2.0 rebuilt the same 1,242 sources in 10.260 s and 19.206 s, respectively
(three runs each). Both used `-O3 -DNDEBUG` and mold. TinyCC used
`-DNDEBUG` and its integrated linker. These figures compare the actual
development and Release configurations.

### Earlier C-only measurements

The checkout had 1,224 C sources on a Linux Ryzen 9 9955HX. The benchmark
used TinyCC 0.9.27, Ninja 1.13.2 and CMake 4.1.2 at 16 jobs on this
machine. The NTFS volume was mounted via FUSE. Times are end-to-end
wall-clock medians of five runs per case with warm filesystem caches.

| Operation | Source and build on NTFS | NTFS source, ext4 build | Source and build on ext4 |
| --- | ---: | ---: | ---: |
| Clean rebuild (1,224 compiles) | 3.262 s | 1.767 s | 0.785 s |
| No-op (zero compiles or links) | 0.426 s | 0.370 s | 0.064 s |
| One source edit (one compile and link) | 0.511 s | 0.394 s | 0.115 s |
| Common header edit (1,198 compiles) | 3.206 s | 1.720 s | 0.755 s |
| Relink (zero compiles) | 0.518 s | 0.364 s | 0.112 s |

Moving the build directory to ext4 cut clean rebuild time by 46%. Moving
the source snapshot there as well cut it by 76%. The benchmark verified the
new shared library's return value with a native C executable after each source edit.

At 16 Ninja jobs on ext4 with compiler caching disabled, the ordinary build
settings gave the following wall-clock medians. GCC and Clang used CMake's
`-O3 -DNDEBUG` Release flags and mold. TinyCC used CMake's `-DNDEBUG`
Release flag and its built-in linker. These are build-time comparisons
for the different compiler configurations.

| Compiler | Clean rebuild | One source edit |
| --- | ---: | ---: |
| TinyCC 0.9.27 | 0.785 s | 0.115 s |
| Clang 21.1.8 | 17.614 s | 0.291 s |
| GCC 15.2.0 | 29.805 s | 0.264 s |

The TinyCC figures use five runs per case. Clang and GCC each use three.
To repeat the Release comparisons, run in the C tools shell and set
`CC=clang` or `CC=gcc`:

```sh
CC=clang CMAKE_C_COMPILER_LAUNCHER= just bench-build-c \
  --output /tmp/datamunge-build-timing --jobs 16 --repeat-short 3 --cases clean c
```

On ext4, Make at 16 jobs rebuilt the same sources in 1.881 s median over
three runs. In the earlier five-run Ninja job sweep with 1,218 sources on
ext4, 16 jobs took 0.790 s,
24 jobs took 0.697 s and 32 jobs took 0.691 s. On NTFS, seven alternating
pairs put the median at 2.871 s with 16 jobs and 2.937 s with 12 jobs.
With the source on NTFS and build output on ext4, those medians were
2.334 s and 2.395 s. That audit favored 16 jobs for the checkout volume.

CMake unity batches of two hit duplicate private definitions. With individual
translation units, an execution trace of the link command showed a single
TinyCC process. Linking the 1,224 objects took 42 ms with TinyCC and 249 ms
with GCC driving mold, each the median of seven runs on ext4. GNU BFD
rejected overlapping unwind records. The earlier audit also found LLD
rejected relocations in TinyCC objects.

The editor compilation database scan now skips CMake's per-target object
directories. Across ten alternating pairs in the populated NTFS build
tree, the scan fell from 255 ms to 133 ms and found the same 16 databases.
This measures just the scan and is separate from the end-to-end timings
above.

```sh
just bench-build-c --output build/build-timing --repeat-short 5
just bench-build-c --output build/build-timing \
  --build-output "${XDG_CACHE_HOME:-$HOME/.cache}/datamunge/bench" --repeat-short 5
```

Run these commands in `nix develop .#c-tools`. To benchmark both source and
build output on the faster volume, set `--output` there. For daily builds,
set `DATAMUNGE_BUILD_ROOT` to a persistent directory on the faster volume.
See [CONTRIBUTING](../CONTRIBUTING.md#native-builds).

### Previous C-only audit

On a Linux Ryzen 9 9955HX with 16 cores and 32 threads, the working tree
contained 1,199 C sources. The table measures wall time through `just` with
warm filesystem caches. Each clean or shared-header case is the median of
three runs. Each no-op or one-source case is the median of five runs.

| Operation | Ninja, 16 jobs, checkout filesystem | Ninja, 16 jobs, ext4 build directory |
| --- | ---: | ---: |
| Clean rebuild | 2.97 s | 1.76 s |
| No-op build | 0.43 s | 0.32 s |
| One C source changed | 0.50 s | 0.43 s |
| Common header changed (1,175 objects) | 2.95 s | 1.69 s |

The checkout was on a FUSE-mounted NTFS volume for both columns. On that
volume, Ninja clean builds at 8, 12, 24 and 32 jobs took 3.17, 2.92, 2.93
and 3.19 s respectively. Make at 16 jobs took 3.50 s. That version of the
recipe capped the default at 16 jobs.
In three additional runs per configuration, direct Ninja cleanup followed
by the build took 2.69 s, compared with 2.85 s through CMake's
`--clean-first`. The TinyCC/Ninja development recipe now runs the clean
tool directly before rebuilding.

An execution trace confirmed that TinyCC linked the shared library in its
own process. Across five link-only trials with the same 1,199 objects, its
median was 0.104 s. GCC driving mold took 0.629 s. GNU BFD rejected
overlapping unwind records. Unity batches of two C files failed on a
duplicate private `maxd` definition. Separate translation units also keep
the one-source case to one object and one link.

Run this in the default or `cpp-tools` Nix shell to exercise the C recipes
in a disposable tree. The benchmark checks the edited shared library with
a native C executable. The results include per-case logs, compiler
configuration, and counts of compiled objects and link steps.

```sh
just bench-build-c --repeat-short 5 --cases clean noop c header link
```

For a checkout on a slow filesystem, `DATAMUNGE_BUILD_ROOT` can point to a
persistent local build directory. See [CONTRIBUTING](../CONTRIBUTING.md#native-builds).

### Earlier TinyCC measurements

The paired clean builds used TinyCC 0.9.27 on a Linux Ryzen 9 9955HX with
16 cores and 32 hardware threads. Each run rebuilt all 1,117 C sources
and linked the shared library. These medians cover five runs per job count
with warm filesystem caches and the case order rotated.

| Ninja jobs | Median clean build |
| --- | ---: |
| 8 | 2.75 s |
| 16 | 2.61 s |
| 24 | 2.76 s |
| 32 | 2.94 s |

- TinyCC linked the same objects in 90 ms median across nine runs. GCC
  driving mold took 536 ms median for the same objects. GNU BFD refused
  these TinyCC objects because of overlapping unwind records.
- Make at 32 jobs took 3.50 s median. Unity batches of two files produced
  73 compile failures from private declarations colliding across source files.
- At 16 jobs, a separate `ninja -t clean` followed by a build took 2.62 s
  median, compared with 2.73 s through `cmake --build --clean-first`.
- With full header tracking, a no-op Ninja build took 0.28 s median and a
  one-source rebuild took about 0.40 s. Dropping system-header dependencies
  did not improve the no-op result.
- ccache took 7.29 s to build from an empty cache and 1.80 s on average
  for two warm clean builds. One changed C file took about 0.39 s with ccache
  and 0.40 s directly. A common header edit rebuilt 1,093 objects and took
  6.96 s with ccache versus 2.57 s directly, using two runs per case.

Use `CC=tcc DATAMUNGE_BUILD_TIMINGS=1 just JOBS=16 clean-build` to repeat
the clean-build check with TinyCC on PATH. An isolated
`DATAMUNGE_BUILD_ROOT` keeps its build tree separate from normal work.

The rest of this report records earlier measurements for the combined Nix
C and C++ workflow, which built both native libraries and the data
preparation executable.

## End-to-end results

All times below include the full `just build` command in a disposable checkout
on the same filesystem. Each checkout used its own Git flake, so tracked edits
also exercised Nix evaluation. Both configurations built the same targets
with GCC 15.2, Release, data assets and HDF5 on, and Arrow off. The
original recipe used Make at 20 jobs. The new default used Ninja, mold and
an isolated ccache at 32 jobs. OS page caches were left intact.

| Operation | Original, seconds | New default, seconds | Less wall time |
| --- | ---: | ---: | ---: |
| Fresh tree, empty compiler cache | 274.87 (273.02–277.73) | 226.60 (225.65–232.61) | 17.6% |
| Unchanged | 19.90 (19.66–20.19) | 2.41 (2.39–2.50) | 87.9% |
| One C edit | 23.61 (22.07–24.11) | 5.96 (4.04–7.39) | 74.8% |
| One C++ edit | 23.94 (23.75–24.12) | 7.68 (6.14–7.72) | 67.9% |
| Relink C++ core and tool | 21.95 (21.70–22.30) | 4.08 (3.86–5.71) | 81.4% |
| Public status header edit (one pair) | 256.01 | 211.41 | 17.4% |

Cells show median (range). There were three full builds and five runs of
each short case per configuration. The pair order was original/default,
default/original, original/default. Each clean build compiled 2,198 units
and linked three targets. The status-header edit recompiled 1,998 units
and linked all three targets. The C edit was verified against the return
value from the newly linked shared library.

| Complete builds, seconds | Samples in run order | Median |
| --- | --- | ---: |
| Original recipe | 274.869, 277.731, 273.024 | 274.87 |
| New default, empty cache | 232.607, 226.597, 225.650 | 226.60 |
| New default, fresh tree with primed cache | 13.229, 12.729, 11.110 | 12.73 |
| One-off `cold` profile, cache disabled | 177.665, 174.186, 173.673 | 174.19 |

The cache-free preset reduced median clean build time by 36.6%.
Each primed-cache build recorded 2,201 direct hits and one configure-time
miss, including the compiler probes. The first clean build populated about
62 MiB of compiler cache. The broad header edit added 1,998 misses. The
median sampled peak for a clean build fell from 25.2 GiB to 9.9 GiB.
The final build trees occupied 305 MiB with Make and 172–174 MiB with
Ninja, excluding the compiler cache.

The raw per-run commands, CMake caches, source digests, timings, sampled peak
memory and cache counters are under `output/build-speed/verified-*/run-*/`
on the measurement host. New benchmark runs default to `output/build-timing/`.
The existing Arrow-enabled development tree and the Nix package have
separate measurements below.

<details>
<summary>Individual short runs in seconds, grouped in run order</summary>

| Case | Original | New default |
| --- | --- | --- |
| Unchanged | 20.159, 19.889, 19.656, 20.194, 19.903 | 2.414, 2.387, 2.432, 2.395, 2.501 |
| C edit | 23.791, 24.112, 23.476, 22.067, 23.610 | 7.391, 7.313, 5.957, 4.036, 5.818 |
| C++ edit | 23.747, 23.819, 24.108, 24.116, 23.942 | 7.703, 7.716, 7.685, 6.144, 6.234 |
| Relink | 22.180, 21.893, 22.301, 21.697, 21.954 | 5.706, 4.078, 5.628, 3.857, 3.891 |

</details>

## Commands used in the earlier combined C and C++ study

- `just build` reuses the Release tree. `just rebuild` rebuilds every target and keeps the compiler cache. The Nix development defaults on this Linux host are GCC, Ninja, ccache and mold.
- `DATAMUNGE_BUILD_PROFILE=cold just build` uses a private precompiled C++ header and bypasses ccache for a one-off build. `DATAMUNGE_BUILD_PROFILE=baseline just build` selects Make, the stdenv toolchain and empty launchers.
- `just test` reuses its separate Debug tree and runs CTest. `nix build .#datamunge` builds the installed package with Make and a private C++ precompiled header on Linux.
- `just bench-build --recipe --generator Ninja --jobs 32 --cache --cases warm noop c cpp header link -- -DCMAKE_LINKER_TYPE=MOLD` measures the complete accelerated workflow in a disposable checkout. Omit `--recipe` for inner CMake measurements. Use `--repeat-short 5` for five measurements of each short case.

## Baseline on this checkout

Measurements below use revision `0c8956a1` with the current working tree, the recipe's local Rosetta override, and the `cpp-tools` shell. The machine has a Ryzen 9 9955HX, 16 cores / 32 hardware threads and 60 GiB RAM. A fresh copy of the core sources and a fresh binary directory were placed on the project filesystem. CMake 4.1.2 selected GCC/G++ 15.2.0 and Unix Makefiles. The build used Release, 20 jobs, shared libraries, data assets and HDF5 enabled, and Arrow disabled, matching the original fresh `just build`. The checkout's existing `build/` has Arrow enabled, so it is a different profile.

| Operation | Wall time | Work observed |
| --- | ---: | --- |
| Fresh configure and generate | 4.11 s | One run |
| Clean compile and link | 241.24 s | 2,198 compilations, both shared libraries and the data tool |
| Unchanged build | 2.15 s median | 7.10, 2.13, 2.15 s in order. Zero compilations or links |
| Edit `algebra/calculus.c` | 4.18 s | One C compilation, both libraries and the tool relinked |
| Edit `algorithms/addition_chain.cpp` | 9.37 s | One C++ compilation, C++ library and tool relinked |
| Enter the recipe's Nix shell and run `true` | 2.95 s median | Three invocations, range 2.91–2.98 s |
| Search and merge the checkout's compilation databases | 0.76 s median | Three runs, range 0.74–0.89 s, benchmark tree excluded, output discarded |

Each edit appended a comment to the disposable source copy with compiler caching disabled. OS page caches were left alone. The configure and build rows are inner CMake timings. Shell and database measurements were taken separately after the builds. At the measured median, consolidating three shell entries into one would save roughly 5.9 s per invocation. Verify that estimate end to end in step 2.

Use `include/datamunge/base/status.h` for the broad-header benchmark. It appeared in 1,998 of the 2,198 compiler dependency files. An edit there exercises a different rebuild cost from either single-source edit. Raw logs and timing drivers for this baseline are under `output/time-plan.HTaUC4/` on the measurement machine.

The baseline core contained 959 C and 1,238 C++ translation units, plus the data tool. The C object library supplied both shared libraries from one compilation of each C file. The original `just build-cpp` configured each time, entered `nix develop` three times with the evaluation cache disabled, built verbosely and searched all of `build/` to merge compilation databases. The original `just test-cpp` deleted its Debug tree before configuring. Tests and source-based examples each include the core as a CMake subproject.

To repeat the inner build timings, use a fresh directory on the project filesystem and enter the same `cpp-tools` shell as the recipe (`just --dry-run build` prints the exact Nix input overrides). From the source root in that shell, run the following commands.

```sh
mkdir -p output
bench_dir=$(mktemp -d ./output/build-timing.XXXXXX)
time env CC=gcc CXX=g++ cmake -S . -B "$bench_dir" -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_LINKER_TYPE=DEFAULT \
  -DCMAKE_C_COMPILER_LAUNCHER= -DCMAKE_CXX_COMPILER_LAUNCHER= \
  -DDATAMUNGE_ENABLE_DATA_ASSETS=ON -DDATAMUNGE_ENABLE_HDF5=ON \
  -DDATAMUNGE_ENABLE_ARROW=OFF
time cmake --build "$bench_dir" --config Release --parallel 20 --verbose >"$bench_dir/full.log" 2>&1
time cmake --build "$bench_dir" --config Release --parallel 20 --verbose >"$bench_dir/noop.log" 2>&1
```

## Implementation sequence

| Step | Change to try | Benchmark and decision |
| --- | --- | --- |
| 1. Make the comparison repeatable | Add a `just bench-build` recipe using isolated source and binary directories outside the project's compilation-database search. Record the actual end-to-end recipe and its component times. Give the recipe a way to select the baseline toolchain after new defaults land. | Reproduce the baseline and the edit cases below before changing defaults. |
| 2. Preserve work between invocations | Keep the Debug test tree. Use its pinned GTest from the shell. Enter the core tools shell once per build, preserve input overrides, and rely on CMake's automatic regeneration for an existing build with the same options. Reconfigure when options change. Merge compilation databases only when inputs change, including additions and removals. Preserve editor coverage for tests, examples and bindings. | Run `just build` and `just test` twice. Count compile and link commands on the second run. Measure shell entry, configure, build, database refresh and test execution separately. Test source addition/removal and a changed feature flag. |
| 3. Shorten clean builds | Add Ninja to the Nix native development shells and trial it at the existing 20 jobs. Then sweep 8, 16, 20, 24 and 32 jobs on this host. Use measured wall time and memory to pick a default, with an explicit jobs override. Compare GCC and Clang as a separate experiment at equal features and optimization. | Compare cold clean builds, no-op builds and one-file edits after each change. Inspect Ninja's build log for the longest compile and link steps and idle workers near the end. Check peak memory under the actual CPU and memory limits. |
| 4. Accelerate repeat compilation and relinking | Trial ccache via `CMAKE_C_COMPILER_LAUNCHER` and `CMAKE_CXX_COMPILER_LAUNCHER`, with a persistent user cache in Nix development shells. Benchmark the normal linker against mold on supported Linux toolchains, with lld as an alternative if warranted. Change one setting at a time. | Measure an empty private compiler cache, a fresh build tree using a primed cache, same-tree edits and a relink with objects already present. Collect hits, misses, cache size and link time. Check that an actual code change changes the executable's behavior. |
| 5. Reduce expensive compilation | Use measured long-running units and compiler dependency files to rank costly includes and high-fan-out headers. Try narrower private includes first. Trial a private C++ precompiled header or small target-specific unity batches only where the profile shows repeated work. | Repeat cold, leaf-edit and shared-header cases. Keep per-source CAD floating-point settings and the NN ISA-specific units, ensure headers compile independently, and verify editor support. Retain changes whose clean-build gain justifies their incremental cost. |
| 6. Apply measured wins to packaging and bindings | Benchmark the installed core via `nix build .#datamunge`. For a Ninja trial, update the derivation's build inputs, generator and Make-only jobserver argument together. Preserve `NIX_BUILD_CORES`. Inspect the existing core and binding source filters before changing them. Trial one installed-core binding and one bundled-core build before broader rollout. | Realize the package once, time `nix build --no-link --rebuild .#datamunge`, then time the same command without `--rebuild` for a store hit. Compare derivation paths after docs-only, binding-only and core edits. Verify installation, linking through CMake and pkg-config, and a native binding smoke test. |

## Defaults and overrides

Ship winning tools in `devShells.cpp-tools` and the default Nix environment used by direnv. Select the measured generator, launcher and linker for the native developer workflow automatically. Keep plain CMake usable with the platform toolchain. Respect explicit generator, compiler, launcher, linker and job selections, and document a single way to request the baseline settings. Test the fallback with optional tools absent. Give incompatible generator or compiler configurations separate binary directories and update recipes that consume those paths. Keep existing configured trees usable during migration.

For package builds, use the Nix store and configured substituters for whole-output reuse. Keep the developer's writable compiler cache local to development. Consider a shared binary cache or distributed compilation only after measuring substitution or transfer time against a local cold build.

## Benchmark protocol for each change

- Pin the source snapshot, flake inputs including local overrides, compiler, optimization, feature flags, target set, job count and hardware. Capture these with each result. Compare locally built Release, the Debug test build and the Arrow-enabled Nix package within their own profiles.
- Run one configuration at a time on an idle host. For adoption, collect at least three paired clean builds and five paired short builds, alternating baseline and candidate. Report individual wall times, median, range and percentage change. Keep output on the same filesystem. State the OS page-cache condition. A cold compiler cache means a fresh private cache directory.
- Cover a clean tree with empty cache, a fresh tree with populated cache, unchanged build, edits to one C file and one C++ file, one high-fan-out public header edit and a link-only rebuild. Replay the same patch from a pristine disposable copy for each pair. For cache tests use an edit that changes generated code. Record how many units compile and which targets relink.
- Time `just build` from outside the shell as well as the underlying commands inside it. For `just test`, time building and running CTest separately. Record elapsed time, aggregate memory high-water mark where available, object/cache disk usage and compiler-cache statistics. Save raw logs locally and append a compact before/after row to this plan for each implementation step.
- Promote an option to the Nix default when the gain repeats outside the observed timing spread with an acceptable memory footprint. Record clean and incremental trade-offs explicitly. Before promotion run the existing native tests, C header checks and install/consumer checks under the winning configuration and smoke-test the baseline override.

## Implementation measurements

The original end-to-end `just build` took 18.382, 18.251, 17.928, 18.114 and 18.101 seconds on the existing Arrow-enabled Release tree (median 18.114 s). The original installed package took 186.402 s for `nix build --no-link --rebuild .#datamunge` with the store populated. Resolving the already realized output took 1.882 s.

A controlled source-filter test evaluated the core, Lua-native and Tcl-native derivations in a disposable checkout. A documentation edit preserved all three derivation paths. A Lua loader edit changed only the Lua package. A C core edit changed all three. The core and staged binding filters already provide the intended isolation.

`just bench-build --generator Ninja --jobs 20 --cases noop c cpp link --repeat-short 5` creates an isolated working-tree snapshot under `output/build-timing/`. Add `--cache --cases warm noop c cpp header link` to exercise a private compiler cache and the shared status header. Add `--recipe` to time the complete `just build` command in a disposable checkout. Extra CMake definitions follow `--`. Each run saves the source digest, CMake cache, elapsed times, compile/link counts, sampled process-tree RSS on Linux, and command logs. OS page caches are uncontrolled.

The first implementation of the single-shell recipe measured 4.739, 4.520, 4.545, 4.524 and 4.575 seconds end to end on the same Arrow-enabled checkout. The median fell from 18.114 to 4.545 seconds (74.9%). All five runs executed zero compile and link commands. The driver seeded the new Ninja tree with the existing core feature options and used its pinned Nix tools. A fixture also verified automatic source addition/removal, adding/removing a binding's compilation database, preserving the merged file's timestamp on a no-op, and enabling then removing a CMake override.

Compiler dependency files and the Ninja log identified the dataset preparation
sources as a group with unusually expensive includes. For example,
`mesh.cpp` pulled in 2,089 project headers through the public umbrella. It
now includes 10 transitively. `text.cpp` includes 15 and `two_stream.cpp`
includes 25. On GCC at 20 jobs, the first clean Ninja comparison took 41.5 s
for the original mesh unit and 4.1 s for the narrowed unit. The two-stream
unit fell from 42.4 to 7.8 s. These are individual compiler wall times under
load. The complete original build took 256.3 s and the first narrowed build
took 226.9 s. The slowest unit, `nn/elementwise.cpp`, took about 93 s in both.

For the existing Arrow-enabled Debug test tree, the first accelerated build
executed 8,766 Ninja actions in 1,454.77 s, including the header checks.
Summed resident memory of the compiler and linker processes reached 47.0 GiB
at 20 jobs. A second full `just test` executed zero compile or link actions.
Its build stage took 1.36 s and its compilation-database stage took 0.80 s.
The first CTest run alone took 934.52 s for 18,165 registered cases.

The repeat CTest run took 934.28 s (939.53 s end to end). Both accelerated runs reported failures
in `NnImageFolder.ResizeMatchesTensorFlow`,
`NnVisionGridSample.MatchesTensorFlowSpatialTransformer`, and
`NnVisionDeformable.MatchesTensorFlowDeformableSamples`. They also failed in
a separately configured Unix Makefiles Debug core built from the original
sources, using the original GoogleTest source files and GCC. The first run
had one additional failure because the point-geometry test opens
`build/cnn-datasets/modelnet` relative to its CTest working directory.
Providing the existing prepared ModelNet fixture there made this test pass
under both configurations. The comparison used the original assertions and
tolerances.

For the installed Arrow-enabled Nix package, Nix passed 32 build jobs on
this host. All six forced rebuilds used the same filtered source, pinned
stdenv and Clang C++ compiler. Make took 179.688, 177.431 and 177.726 s
(median 177.726 s). Ninja took 176.434, 177.446 and 179.481 s (median
177.446 s). The 0.16% difference falls within the run-to-run spread. The
package therefore retains the Make default and accepts `useNinja = true` when
importing `nix/datamunge.nix`. Both generators honor `NIX_BUILD_CORES`.
Resolving the already realized Ninja output took 0.734 s.

The installed package passed a C pkg-config consumer, a C++ pkg-config
consumer, and a C++ `find_package(datamunge CONFIG REQUIRED)` consumer.
The pure C shared library's ELF dependencies had no C++ runtime. The native
Lua test passed in each of the four trials below. ELF inspection confirmed
that the installed-core module depends on the shared core, the bundled module
carries it statically, and the accelerated module used mold.

| Lua workflow, 20 jobs | Configure, including any bundled core | Build module |
| --- | ---: | ---: |
| Installed core, Make | 0.37 s | 32.78 s |
| Installed core, Ninja, empty ccache, mold | 0.33 s | 31.28 s |
| Bundled static core, Make | 227.94 s | 32.43 s |
| Bundled static core, Ninja, empty ccache, mold | 243.59 s | 34.61 s |

These single-run cold packaging trials support keeping the binding's native
CMake workflow and explicit tool controls. The bundled build now honors
`CMAKE_BUILD_PARALLEL_LEVEL` and builds both static archives required by the
install step.

### Generator comparison on the original sources

The following inner CMake builds use GCC, 20 jobs, the platform linker and
disabled compiler launchers. Each generator had three clean runs and fifteen
short runs per case. One earlier pair overlapped a direnv-triggered package
build and was replaced. OS page caches were left intact. Times are seconds.

| Operation | Make median (range) | Ninja median (range) | Compile / link actions |
| --- | ---: | ---: | ---: |
| Clean | 261.98 (257.28–265.44) | 256.23 (254.85–256.30) | 2,198 / 3 |
| Unchanged | 2.40 (2.30–7.47) | 1.12 (1.03–1.28) | 0 / 0 |
| C edit | 9.50 (4.52–9.71) | 3.45 (3.31–3.67) | 1 / 3 |
| C++ edit | 9.62 (9.22–10.00) | 3.72 (3.57–4.00) | 1 / 2 |
| Relink C++ core and tool | 9.06 (8.90–9.27) | 3.38 (3.23–3.63) | 0 / 2 |

Clean Make samples were 265.440, 261.983 and 257.276 s. Clean Ninja samples
were 256.295, 254.853 and 256.228 s. In one Ninja trace, 20 workers were busy
with 20 s to go. Four were busy with 5 s to go and one with 2 s to go.

### Parallel jobs on this host

Each row builds the same original Release sources with GCC, Ninja, the
platform linker and no compiler cache. The 20-job timing is the median of
the three controlled generator runs. Every other job count has one clean
run. RSS sums the sampled resident sets of the build and its descendants,
so shared mappings can be counted more than once.

| Jobs | Clean build (s) | Sampled peak RSS (GiB) |
| ---: | ---: | ---: |
| 8 | 394.62 | 10.6 |
| 16 | 266.57 | 20.9 |
| 20 | 256.23 | 25.3 |
| 24 | 246.03 | 26.8 |
| 32 | 216.21 | 30.0 |

The native Release default uses up to 32 available CPUs. The 32-job build
took 15.6% less time than the 20-job median. Debug retains its 20-job cap
because its measured peak was already 47 GiB on this 60 GiB machine.
Use `just JOBS=8 build` or `CMAKE_BUILD_PARALLEL_LEVEL=8 just test` to set a
lower limit. Nix package builds honor `NIX_BUILD_CORES`.

### Compiler cache, shell entry and precompiled headers

Selecting only mold on the original GCC/Ninja sources at 20 jobs reduced
the median relink from 3.38 to 2.52 s. The five mold relinks ranged from
2.40 to 2.61 s, compared with 3.23 to 3.63 s for the platform linker.
Median C and C++ edit builds went from 3.45 to 2.82 s and from 3.72 to
2.89 s, respectively. The clean mold run took 253.109 s. The developer
recipe selects mold on Linux when it is available.

On the original sources with GCC, Ninja, the platform linker and 20 jobs,
adding only ccache took 286.389 s to compile and link with an empty cache,
compared with 256.228 s median without a launcher. Recreating the tree
with a primed cache took 4.765 s to configure and 8.104 s to build, with
2,198 direct hits and zero build misses. The private cache occupied about
63 MiB after this run. The real status-header edit took 264.560 s and caused
1,998 compiler-cache misses.

A fresh-tree rebuild with a primed cache was timed after deleting the build
directory while retaining the private compiler cache in the same checkout.
These preliminary recipe trials used a fixed flake path while editing a
disposable source tree. The final comparison uses each checkout's own
flake so Nix also sees tracked source edits. With Ninja, ccache and mold,
the GCC recipe at 20 jobs took 263.83 s
with an empty cache and 12.99 s with a primed cache. The warm run reported
2,201 direct hits and one miss across configure and build. With Clang and 32
jobs, the corresponding first measurements were 188.51 and 12.59 s. Changing the status enum rebuilt
1,998 units, with 1,998 misses under Clang.
That complete recipe took 167.83 s. The C edit case checked the newly linked
library's changed return value after every build.

Five alternating runs of the same pinned Nix shell and local Rosetta input
measured shell entry independently. With the evaluation cache disabled they
took 3.153, 3.105, 3.097, 2.975 and 2.995 s. With it enabled they took
1.147, 1.140, 1.182, 1.125 and 1.174 s. The native recipes now use Nix's
normal evaluation-cache setting and preserve the input overrides.

All three `cold` runs used GCC, Ninja, 32 jobs, mold, a private PCH and
empty compiler launchers. The resulting tree occupied 235 MiB. The five
no-op builds took 2.38 (2.34–2.43) s, C++ edits 4.04 (3.95–7.43) s, and relinks
3.88 (3.62–5.67) s, reported as median (range).

The private C++ PCH contains seven standard library headers. C objects and
C++ sources with their own compiler options or definitions compile
independently, including the CAD, NN and ISA-specific units. At 20 jobs, the
GCC PCH trial with a fresh private ccache took 207.45 s. Recreating the build
tree with the primed cache still took 142.80 s. ccache reported 1,093 PCH
requests it could not cache. Cached developer builds therefore leave the PCH
off. The Linux Release recipe enables it when its C++ launcher is empty.
Plain CMake exposes `DATAMUNGE_PRECOMPILE_HEADERS` with an initial value of
`OFF`.

On the narrowed sources with GCC, Ninja, 20 jobs and no compiler cache,
three clean builds took 226.911, 218.798 and 226.095 s. Adding only the
private PCH gave 199.886, 184.883 and 193.664 s, a 14.3% reduction in
the median. A single status-header edit took 213.445 s without PCH and
182.006 s with PCH. Fifteen C++ leaf edits per configuration had medians of
3.73 and 3.58 s. The no-op medians were 1.08 and 1.12 s. Narrowing the
includes also reduced sampled peak memory from 25.3 GiB in the original
20-job Ninja build to 6.7 GiB without PCH.

The installed Nix package has no writable developer compiler cache. Its
Make/Clang PCH rebuilds took 145.176, 146.357 and 145.322 s, compared with
177.726 s median without PCH. A further interleaved Make build without PCH
took 177.808 s. Linux package builds enable PCH by default, with
`usePrecompiledHeaders = false` available on import.

The final Make/PCH package from the checkout took 145.95 s to realize,
144.65 s to force-rebuild, and 3.06 s for a subsequent store hit. The
installed Lua test, C and C++ pkg-config programs, and CMake C++ consumer
passed against that output. The Clang Debug build at 20 jobs completed all
8,766 actions in 1,103.52 s. Its sampled peak was 25.2 GiB and the complete
build-only invocation took 1,117.68 s. The earlier GCC Debug build took
1,454.77 s and reached 47.0 GiB. The point-geometry test now accepts the
standard prepared dataset cache when its local fixture directory is absent.

### Compiler selection and correctness

On the original GCC/Ninja workload at 20 jobs, substituting Clang 21.1.8
for both C and C++ gave a 207.313 s clean Release build at 16.0 GiB peak,
versus 256.228 s median and 25.3 GiB with GCC. The native workflow retains
the pinned stdenv compiler, GCC 15.2 on this host, based on the suite
results below. Clang reduced the cold Debug build to 1,103.52 s and passed
18,107 CTest registrations, with 48 skips and 10 failures. GCC had 48 skips
and three failures in the same suite. The seven additional failing
registrations represent four distinct tests.

| Additional Clang failure | What the test observed |
| --- | --- |
| `Dir.ResolvesTemplatesAliasesAndInheritedMembers` | The public type name printed as `DenseMatrix<>` instead of `DenseMatrix<double>`. |
| `FalsePositionTrace.FullFiniteInterpolationAvoidsOverflowOrInvalid` | The guarded finite interpolation raised a floating-point exception flag. |
| `NearestNeighborTrace.CompleteGuardsWideDistancesOwnershipAndOriginalStudy` | Values compared for exact equality differed in the last bit. |
| `NnBlas.ThreadedGemmSharesPackedBlocksAndIsIndependentOfTheThreadCount` | The deterministic threaded GEMM check failed. |

Running the GCC test executable against the Clang core reproduced the three
additional numerical failures. Running the Clang test executable against the
GCC core reproduced the type-name difference. Clang remains available
through explicit `CC` and `CXX` settings. The installed Nix package already
used Clang for C++. Its previous and PCH-enabled outputs had identical
outcomes on these four checks and the three TensorFlow checks.

### Normal commands on this checkout

On the existing Arrow-enabled Release configuration, the final single-shell
`just build` took 4.567, 2.673, 2.677, 2.726 and 2.772 s on unchanged
sources (median 2.726 s). All five runs had zero compile or link actions.
The original recipe's median on the same configuration was 18.114 s, an
85.0% reduction. A final `just rebuild` took 232.913 s with 2,198 cache
misses. Its immediate repeat took 6.607 s with 2,198 direct hits and zero
misses. Both rebuilt every target, including both shared libraries and the
data preparation executable. The warm build stage took 4.58 s and checking
the compilation databases took 0.83 s.

The default Nix shell entered the native workflow with GCC/G++. The baseline,
cold and explicit Clang selections built the small native probe. A second
probe removed Ninja, ccache and mold from PATH and successfully built with
Make and the platform linker. Regression checks passed for adding and
removing sources and compilation databases, preserving the merged database
on a no-op, changing and removing an override, and recovering from a failed
configure. The CMake compilation database confirmed that the C objects,
CAD predicates, x86 ISA-specific kernels and the renderer with a per-source
definition compiled without PCH while an ordinary C++ unit used it.

The final `just test` on the retained GCC Debug tree ran all 18,165 CTest
registrations with the fixture fallback in place. There were 18,114 passes,
48 skips and the same three TensorFlow comparison failures reproduced on
the original Make build. The point-geometry test passed without a temporary
fixture link. The build stage took 36.14 s after the CMake and fixture edits,
the compilation database took 0.98 s, CTest took 942.02 s, and the whole
command took 983.14 s.
