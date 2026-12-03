---
name: change-library
description: Implement or change this repository's C/C++ library and generated language bindings using its canonical core, native packaging, and documented symbol contracts.
---

# Change the library and its bindings

Read [AGENTS.md](../../AGENTS.md) before choosing a source file or workflow. The
current project is named in the root `CMakeLists.txt`; old template names in
instructions do not identify a separate core library. Preserve renameability.

Find the canonical definition under `include/` and `src/datamunge/` before
editing a language facade. Extend behavior in the core first and keep glue thin.

## C is canonical for ported units

The core is moving to pure C17 under [plans/c-port.md](../../plans/c-port.md).
When `include/datamunge/<module>/<unit>.h` exists, the C code is the source of
truth and `<unit>.hpp` is a wrapper:

- Change `<unit>.h` / `<unit>.c` first, then the C++ wrapper in the same patch.
- Follow the plan's conventions: `datamunge_<module>_<snake_name>` functions,
  C++ type names verbatim (`datamunge_<module>_<CxxType>`, methods
  `<CxxType>_<method>`), `datamunge_status` returns with `datamunge_error()`,
  strided views from `base/view.h`, `datamunge_alloc`/`datamunge_free` for
  returned memory, function pointer + `void* userdata` callbacks.
- C++ wrappers use `base/bridge.hpp`: `check()` turns a status into the same
  `std::` exception and message as before, `Handle<T, free>` owns handles, and
  `guard()` wraps every callback trampoline so exceptions never unwind through C.
- Keep the old C++ behavior bit-for-bit: same loop and summation order, same
  exception types and messages. Differential-test the port against
  `git show HEAD:<old file>` and keep the unit's existing GTests passing.
- Add `tests/c/<module>/<unit>_test.c` (plain `main` with `tests/c/check.h`;
  return 77 to skip). It is registered as CTest `c.<module>.<unit>`. Every
  public `.h` must compile alone as C17 `-pedantic` and as C++ (`c_header_check`).
- `libdatamunge_c` must not need the C++ runtime. Platform services (threads,
  `dl`, clocks) come from the private `src/datamunge/base/platform/` layer.
- Tick the unit's row in `plans/c-port/<module>.md` and rerun
  `python3 scripts/c_port_inventory.py`.
The normal entry points are `just prebuild-<lang>`, `just build-<lang>`, and
`just test-<lang>`; inspect the actual recipe before selecting a shell. Use the
language's native test runner and package layout. `.#cpp-tools` provides build
tools without first building an installed copy of the library; `.#cpp` also
provides an installed core and suits installed-library workflows.

Distinguish handwritten wrappers from generated output by inspecting their
headers and regeneration scripts. SWIG interfaces are under `prebindings/` and
language-specific `swig/` directories. Python/R core regeneration uses
`scripts/prebuild_bindings.py`; NN APIs and examples have separate generators.
Prefer the existing `just` recipe over inferring that one generator covers all
interfaces. Keep deterministic outputs and update generated files only through
their source generator.

Apply [maintain-docs](../maintain-docs/SKILL.md) to changed or added symbols and
update their contracts in the same patch. For a new binding, follow the Binding
Contract in AGENTS.md, including loading/function/object-lifetime tests, a dev
shell, package metadata, and truthful implementation status. A missing-doc audit
is useful evidence but does not replace behavior tests.

Choose checks proportional to changed behavior. Comments alone need Doxygen and
representative symbol-help checks; build logic needs its actual configure/build
path; binding changes need regeneration and affected native tests. Report
remaining coverage and environment limitations precisely. Keep unrelated working
tree changes intact.

Model figures follow one name per figure: `plot_tree`, `plot_decision_regions`,
`plot_importance`, `plot_roc`, `plot_calibration`, `plot_residuals` and
`plot_coefficients`, plus `plot_diagnostics()` for a family's standard panel.
Older names (`plot_feature_importance`, `plot_residuals_vs_fitted`,
`plot_decision_tree`, `plot_discriminant_regions`, `plot_multinomial_regions`)
remain as the implementations; the uniform names forward to them. Take class
colours from `graphics::class_color()` (`plot/palette.hpp`) and continuous
scales from `ColorScale::sequential()`/`diverging()` rather than local palettes.
