/// @file rayleigh_quotient_iteration.cpp
/// @brief C++ adapters for native residual-stopped Rayleigh quotient iteration.
#include <datamunge/algorithms/rayleigh_quotient_iteration.h>

#include <datamunge/algorithms/rayleigh_quotient_iteration.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>

namespace datamunge::algorithms {
namespace {

using Matrix    = std::vector<std::vector<double>>;
using NativeRun = datamunge_algorithms_RayleighRun;

/// @brief Copy one actual initial or completed Rayleigh state.
datamunge_status capture(void* context, const datamunge_algorithms_RayleighStep* step) noexcept {
  return base::guard([&] {
    auto&       steps = *static_cast<std::vector<RayleighStep>*>(context);
    const auto& d     = step->diagnostics;
    const auto  x     = step->vector;
    steps.push_back(
        {step->iteration,
         step->shift,
         {d.value, {x.data, x.data + x.size}},
         d.residual,
         d.relative_residual,
         step->converged});
  });
}

/// @brief Adapt borrowed rows and optional owning history to the native producer.
RayleighRun run(
    const Matrix&              matrix,
    const std::vector<double>& start,
    const RayleighOptions&     options,
    bool                       trace) {
  std::vector<datamunge_cvec_f64> rows;
  rows.reserve(matrix.size());
  for (const auto& row : matrix)
    rows.push_back(datamunge_cvec_f64_of(row.data(), row.size()));
  RayleighRun out;
  NativeRun   native{};
  base::check(datamunge_algorithms_rayleigh_iteration(
      {rows.data(), rows.size()},
      datamunge_cvec_f64_of(start.data(), start.size()),
      {options.max_iterations, options.tolerance, options.max_order, options.max_trace_entries},
      trace ? capture : nullptr,
      &out.steps,
      &native));
  const base::Handle<NativeRun, datamunge_algorithms_RayleighRun_free> owner(&native);
  out.pair              = {native.diagnostics.value, {native.vector, native.vector + native.size}};
  out.residual          = native.diagnostics.residual;
  out.relative_residual = native.diagnostics.relative_residual;
  out.converged         = native.converged;
  out.solves            = native.solves;
  out.factorizations    = native.factorizations;
  out.matrix_vector_products = native.matrix_vector_products;
  return out;
}

} // namespace

RayleighRun rayleigh_iteration_run(
    const Matrix&              matrix,
    const std::vector<double>& start,
    const RayleighOptions&     options) {
  return run(matrix, start, options, false);
}

RayleighRun rayleigh_iteration_trace(
    const Matrix&              matrix,
    const std::vector<double>& start,
    const RayleighOptions&     options) {
  return run(matrix, start, options, true);
}

EigenPair rayleigh_quotient_iteration(
    const Matrix&        matrix,
    std::vector<double>  start,
    int                  iters,
    std::vector<double>* residuals) {
  if (iters < 0)
    throw std::invalid_argument("Rayleigh: negative step budget");
  RayleighOptions options;
  options.max_iterations = static_cast<std::size_t>(iters);
  auto result            = run(matrix, start, options, residuals != nullptr);
  if (residuals)
    for (const auto& step : result.steps)
      residuals->push_back(step.residual);
  return std::move(result.pair);
}

Matrix rayleigh_example_matrix() {
  const auto native = datamunge_algorithms_rayleigh_example_matrix();
  Matrix     out;
  out.reserve(native.rows);
  for (std::size_t i = 0; i < native.rows; ++i) {
    const auto* row = native.data + static_cast<std::ptrdiff_t>(i) * native.row_stride;
    out.emplace_back(row, row + native.cols);
  }
  return out;
}

} // namespace datamunge::algorithms
