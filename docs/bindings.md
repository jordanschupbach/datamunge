# SWIG bindings

The layout follows the pattern in `~/projects/charm`: a C++ core, per-language
SWIG interfaces, generated native wrappers and proxy classes, and packages built
with the language's standard tools. Existing public module names are preserved.
Python and R wrap `NnTensor` and `NnModel` from `include/datamunge/nn/api.hpp`;
this facade keeps tensor computation, automatic differentiation, and training in
C++. Values cross the boundary as copied numeric vectors in row-major order.
These are not zero-copy NumPy or R-array views.

## Python

```sh
just prebuild-python  # SWIG -> src/datamunge_python_wrap.* and src/pydatamunge/datamunge.py
just build-python    # build/install a wheel in build/venv/pydatamunge-run
just test-python     # pytest against that installed wheel
just repl-python
```

```python
from pydatamunge import NnTensor
x = NnTensor([1, 2, 3], [3], "float64")
x.set_requires_grad(True)
x.square().sum().backward()
print(list(x.grad().values()))  # [2, 4, 6]
```

Outside Nix, install a C++23 compiler, Python >=3.9, SWIG, setuptools and wheel.
Generate once with `python scripts/prebuild_bindings.py python`, then use
`python -m pip install .`. To distribute, run `python -m build`; install `build`
first. The source archive includes the generated wrapper, all core sources and
headers, so installing the archive does not require SWIG. The default package
compiles its core into the extension and needs no separately installed dylib.
Build parallelism defaults to four jobs; override with
`CMAKE_BUILD_PARALLEL_LEVEL`. macOS uses Accelerate; other platforms currently
use the portable numeric kernels in self-contained builds.

## R

```sh
just prebuild-r       # SWIG -> src/datamunge_r_wrap.* and R/datamunger.R
just build-r          # R CMD INSTALL into build/r/library
just test-r           # testthat against that installed package
just repl-r
```

```r
library(datamunger, lib.loc = "build/r/library")
x <- NnTensor(c(1, 2, 3), as.integer(3), "float64")
x$set_requires_grad(TRUE)
x$square()$sum()$backward()
as.numeric(x$grad()$values()) # 2 4 6
```

Outside Nix, install R with its development tools, a C++23 compiler, Python 3
(for regeneration only), SWIG and testthat. Generate with
`python3 scripts/prebuild_bindings.py r`, then run `R CMD INSTALL .`.
`just package-r` (or `python3 scripts/build_r_source.py`) stages only the R
package inputs and invokes `R CMD build` to create `dist/datamunger_*.tar.gz`;
this avoids following the development checkout’s cyclic Node/direnv symlinks.
The archive contains generated wrappers; recipients do not need SWIG or Python.
`src/Makevars` uses R's normal compile/link rules rather than recursively calling
`R CMD SHLIB`. `src/Makevars.win` supplies the corresponding Rtools build rules.
No build links X11: the interactive viewer (`show()`) loads libX11 at run time
and reports an error if it is absent; plotting to files always works.
macOS uses Accelerate; other systems use portable kernels.

## Shared core builds and regeneration

Both packages support explicit `DATAMUNGE_USE_SYSTEM_LIB=1` builds using
`pkg-config datamunge`. Nix packages use this to compile the core once, including
its detected BLAS/LAPACK, Arrow and display support. Those packages depend on the
installed core; the default source packages are self-contained. Unix system-core
builds include an rpath to the reported library directory. System-core builds on
Windows are not covered by this workflow.

Edit the `.i` files and C++ headers, never the generated proxy/wrapper files.
The regeneration script stages output before replacing it, so a SWIG failure
preserves the previous generated files. The repository pins its SWIG fork in
`flake.lock`; the Python/R shells include it. Linux source-package CI uses the system SWIG package. Regenerate with the same SWIG version for reproducible
output. C++ tensor exceptions become Python/R errors; SWIG owns returned tensor
and model objects and releases them when collected.

## Audit and remaining scope

The existing `lib_sources.txt` correctly listed the core sources. The Python
source-distribution manifest omitted `src/datamunge`, so archives could not
reliably build independently. It now includes that tree, while setuptools
collects the same canonical source directory as CMake. R's old build hard-coded
X11 and called `R CMD SHLIB` recursively. The installed-package workflows now
avoid source-tree imports and `testthat::test_local`, which could mask packaging
problems or load a stale installed library. Tests cover imports, operations,
training, gradients, serialization and object lifetimes.

Other language packages and their existing `just prebuild-*`, `build-*` and
`test-*` commands are preserved. The README's existing implemented markers do
not imply tensor facade parity: only Python and R currently expose `nn/api.hpp`.
Extending that facade to other languages, zero-copy array typemaps, public wheel
publishing, and CRAN submission checks remain separate work. The packages have
not been certified for CRAN or tested locally on Windows/Linux in this pass;
Linux CI now builds both from their source archives.

## Validation for this pass

On macOS arm64 with Python 3.13.11, R 4.5.2 and SWIG 4.6.0:

- Built the self-contained Python wheel; installed it into a separate virtual
  environment and passed all 28 pytest tests, including the installed-package checks.
- Built and installed the self-contained R source archive; passed all 91
  testthat assertions with no test warnings or skips.
- Installed both source archives with `DATAMUNGE_USE_SYSTEM_LIB=1` against the
  Nix-built core; the same 28 Python tests and 91 R assertions passed.
- Both source archives contain all 271 core C++ translation units. The R source
  archive contains no compiled libraries or object files.
- Repeated generation preserves both generated bytes and file timestamps;
  unchanged wrappers no longer force an expensive recompilation.

Linux source-archive CI jobs were added but have not run locally. Windows build
rules are supplied but remain unverified. These checks do not constitute a CRAN
submission review or a published PyPI wheel release.

## NN example catalogue

The optional [Python NN example extension](../examples/python/nn/README.md) wraps
all 165 canonical C++ experiments from sections 1 and 2. Build it with
`just build-nn-python`. It is separate from the core tensor/model binding and
shares the C++ architecture and training implementations.

### Optional R neural network examples

`just build-nn-r` installs the standard `datamungerNN` companion package in
`build/r/library`. It mirrors all 165 Python CNN and autoencoder experiments
through the same C++/SWIG entry points. Use `just test-nn-r`,
`just run-nn-r NAME`, `just run-all-nn-r`, and `just package-nn-r`.
See [the R NN examples](../examples/r/nn/README.md) for options and validation.

### Functional NN API and language migration

Python now exposes the C++ functional API as `pydatamunge.nn`; R exposes it as
`datamungerNN::nn`. Bindings are generated from `prebindings/nn/src/nn.i` using
`scripts/prebuild_nn_api.py`. They include named parameter stores, layers,
optimizers, differentiation, batching, tensor I/O and dataset loading. Python
ships this API in its normal core wheel, independently of the optional compiled
reference extension. R's companion package can be built without the reference
bridge using `python3 scripts/build_nn_r_core.py`, or with the separate legacy
reference tooling. `just build-nn-r` now prepares the native package using R/SWIG
and installs it with `R CMD INSTALL`.

Three native-language ports are currently complete: CNN MNIST, explicit im2col
convolution, and the undercomplete autoencoder. Other catalogue entries remain
compiled references; they have not yet been rewritten. Callback-based custom
functions, gradient checkpointing and reversible callbacks are not exposed by
this initial functional interface.

The standard NN R commands now use an R-only toolchain: `just prebuild-nn-r`
runs `scripts/prebuild_nn_r.R`, `build-nn-r` uses `R CMD INSTALL`, and
`run-nn-r` invokes `Rscript` and `datamungerNN::nn_example_run` directly in the
Nix R shell. Only genuine R implementations are listed; legacy compiled
experiment wrappers and the Python R runner are outside this workflow.


## Rust

The Rust crate `datamunge` (`src/datamungerust/datamunge`) is generated by Rosetta from
`src/datamungerust/rosetta` (`just prebuild-rust`). It binds the whole public API over the C ABI
library `libdatamunge_rust` (`just build-rust`), and its rustdoc comments carry the Doxygen
documentation (`cargo doc`, and mep's Rust server). Every call returns `datamunge::Result`; C++
exceptions become `Error`s whose `kind()` names the exception, and never unwind into Rust.

```rust
use datamunge::*;

let x = [0.0, 0.25, 0.5, 0.75, 1.0];
let fit = BSplineRegression::new(&x, &x, 4)?;
let predicted = fit.predict(&[0.5])?;
assert!((predicted[0] - 0.5).abs() < 1e-10);
```

Build with `just build-rust`, test with `just test-rust` (`tests/rust`) and run the examples in
`examples/rust` with `just TARGET=<name> run-rust` or `just run-all-rust`. A program depends on
the crate by path and is built with `DATAMUNGE_RUST_LIB_DIR` naming the directory of
`libdatamunge_rust` (the justfile's `RUST_ENV` also adds an rpath).

## Other Rosetta bindings

These bindings are generated by Rosetta the same way as Rust: `src/datamunge<lang>/rosetta/{bindings.hpp,policy.json}`
select the API, `just prebuild-<lang>` (`scripts/prebuild_bindings.py <lang>`) writes the C ABI library sources
`src/datamunge_<lang>_wrap*.cpp` and the language files (committed, with the Doxygen documentation in the
language's own doc comments), and `just build-<lang>` installs both into `build/<lang>/prefix`. Each has
`just test-<lang>` (`tests/<lang>`), `just TARGET=<name> run-<lang>` and `just run-all-<lang>` over the 31
examples in `examples/<lang>`, a dev shell `nix develop .#<lang>`, a package `.#datamunge<lang>` and a check
`.#checks.<system>.<lang>`.

| Language | Generated files | Installed in `build/<lang>/prefix` | Use it |
|---|---|---|---|
| Visual Basic | `src/datamungevb/Datamunge.vb`, `.vbproj` | `share/dotnet/DatamungeVB` | `ProjectReference` to the project; `DATAMUNGE_VB_LIBRARY` |
| PHP (8.1+, FFI) | `src/datamungephp/php/datamunge.php` | `lib`, `share/php/datamunge` | `require 'datamunge.php'`; `DATAMUNGE_PHP_LIBRARY`; `just repl-php` |
| Perl | `src/datamungeperl/lib/Datamunge.pm` | `lib/perl5` | `use Datamunge qw(:all)` with `PERL5LIB`; `just repl-perl` |
| Swift | `src/datamungeswift/Datamunge` (package) | `lib` (libDatamunge, `swift/Datamunge.swiftmodule`), `share/swift` | `import Datamunge`; the justfile's `SWIFTC` |
| Free Pascal | `src/datamungepascal/pascal/datamunge.pas` | `lib`, `lib/fpc/datamunge` (compiled unit) | `uses datamunge`; the justfile's `FPC` |
| Dart (3.3+) | `src/datamungedart/datamunge` (package) | `lib`, `share/dart/datamunge` | pubspec `path:` dependency; `DATAMUNGE_DART_LIBRARY` |
| Ada 2022 | `src/datamungeada/ada/datamunge.ads`, `.adb`, `.gpr` | `lib`, `lib/ada/datamunge` (compiled package) | `with Datamunge`; the justfile's `GNATMAKE` |
| Objective-C | `src/datamungeobjc/objc/DM.h`, `DM.m` | `lib` (libDM), `include/DM` | `#import "DM.h"` (GNUstep, ARC); the justfile's `OBJCC` |
| SWI-Prolog | `src/datamungeprolog/prolog/datamunge.pl` | `lib`, `prolog/datamunge.pl` | `use_module(library(datamunge))`; `just repl-prolog` |
| Haskell (GHC) | `src/datamungehaskell/haskell/Datamunge.hs`, `Datamunge/Rosetta.hs` | `lib`, GHC package in `lib/haskell/package.db` | `-package-db ... -package datamunge`; `just repl-haskell` |

Swift comes from a second nixpkgs revision (the flake input `nixpkgs-swift`), because the main revision has no
cached Swift toolchain. The dev shells export the `MEP_<LANG>_PATH` variables, so mep's language servers show
the generated documentation on hover.

## Installing as a package

Every binding installs through its ecosystem's own tool (plans/native-packaging.md). The packages
link the installed datamunge core, found through `pkg-config datamunge`. With
`DATAMUNGE_USE_SYSTEM_LIB=0` and `DATAMUNGE_SOURCE_DIR=<checkout>`, the core is built from source and
linked in instead. Python and R always build it in, unless `DATAMUNGE_USE_SYSTEM_LIB=1`. Ecosystems
whose build tool cannot run CMake support only the installed core; their rows say "system".

`just verify-install-<lang> [system|bundled] [1]` installs a staged package from a scratch directory
and runs a smoke program. With `1` it also runs the registry's dry-run validation, and nothing is
published. `scripts/stage_package.py <lang> <dir>` produces the self-contained package directory the
tool consumes. `just nix-check-install [<lang>]` builds the Nix derivations under `nix/native`, which
use the ecosystem's nixpkgs builder, and a consumer of each. `overlays.default` places those packages
in their nixpkgs sets.

| Language | Native install | Manifest | Registry dry run | Nix (`nix/native`) |
|---|---|---|---|---|
| Python | `pip install` | `pyproject.toml`, `setup.py` | `python -m build` + `twine check` | `buildPythonPackage` |
| R | `R CMD INSTALL` | `DESCRIPTION` | `R CMD check --as-cran` | `buildRPackage` |
| JavaScript | `npm install` | `package.json`, `binding.gyp` | `npm publish --dry-run` | `buildNpmPackage` |
| Rust | `cargo add` | `src/datamungerust/datamunge/Cargo.toml` | `cargo package` | `buildRustPackage` (consumer) |
| C# / VB | `dotnet add package` | `Datamunge.csproj` / `Datamunge.vbproj` | `dotnet pack` + package validation | `dotnet pack` derivation |
| Java | Maven dependency | `src/datamungejava/pom.xml` | Central requirements (`mvn install`) | `buildMavenPackage` |
| Go | `go get` (system) | `src/datamungego/go/datamunge/go.mod` | `go vet` + `go mod verify` | `buildGoModule` |
| Ruby | `gem install` | `datamunge.gemspec`, `ext/datamunge/extconf.rb` | `gem build` (no warnings) | `buildRubyGem` |
| Perl | `cpanm` / `perl Makefile.PL` | `Makefile.PL` | `make distcheck` | `buildPerlPackage` |
| Lua | `luarocks install` | `datamunge-0.0.1-1.rockspec` | `luarocks lint` + `pack` | `buildLuarocksPackage` |
| PHP | `composer require` | `composer.json` (+ `vendor/bin/datamunge-build-native`) | `composer validate --strict` | `composer archive` derivation |
| Julia | `Pkg.add` | `Project.toml`, `deps/build.jl` | General-registry rules | `deps/build.jl` derivation |
| Haskell | `cabal install` (system) | `datamunge.cabal` | `cabal check` | `callCabal2nix` |
| OCaml | `opam install` / dune | `datamunge.opam`, `dune-project` | `opam lint` | `buildDunePackage` |
| Swift | SwiftPM dependency (system) | `Package.swift` | `swift package describe` | SwiftPM consumer |
| Dart | `dart pub add` | `pubspec.yaml`, `hook/build.dart` | `dart pub publish --dry-run` | `buildDartApplication` (consumer) |
| D | `dub add` | `dub.json` | dub.json fields + `dub describe` | `buildDubPackage` |
| Octave | `pkg install` | `DESCRIPTION`, `src/Makefile` | Octave Packages fields | `buildOctavePackage` |
| Prolog | `pack_install` | `pack.pl` | pack metadata | `pack_install` derivation |
| Common Lisp | ASDF / Quicklisp | `datamunge.asd` | system metadata | `sbcl.buildASDFSystem` |
| Ada | `alr with` | `alire.toml`, `datamunge.gpr` | `alr show` + index fields | gprbuild derivation |
| Fortran | fpm dependency (system) | `fpm.toml` | fpm.toml fields + build | fpm derivation |
| Pascal | `fppkg` / `fpmake install` | `fpmake.pp` | `fpmake archive` | fpmake derivation |
| Guile | Guix (`guix build -f guix.scm`) | `guix.scm` | `guix repl` evaluation | CMake derivation |
| Objective-C | GNUstep-make `make install` | `GNUmakefile` | (no registry) | GNUstep-make derivation |
| Tcl, COBOL, APL | CMake install of the source release | `CMakeLists.txt` | (no registry) | CMake derivations |
| C++ | CMake `find_package` / pkg-config | `datamungeConfig.cmake`, `datamunge.pc` | (no registry) | `nix/datamunge.nix` |
