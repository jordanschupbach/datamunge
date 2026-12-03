# Faster datamunge builds on Nix

The default Nix workflow cut a fresh Release build from 4 min 35 s to 3 min 47 s on this host. An unchanged build takes 2.4 s. The measurements include both native libraries and the data preparation executable. The Debug suite and installed Nix package have separate timings because they use different flags, features and targets.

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

## What to run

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
