/// @file inverse_iteration.cpp
/// @brief C++ adapters for native fixed-shift inverse iteration.
#include <datamunge/algorithms/inverse_iteration.h>

#include <datamunge/algorithms/inverse_iteration.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>

namespace datamunge::algorithms {
namespace {

using detail::EigMatrix;
using NativeRun = datamunge_algorithms_InverseIterationRun;

/// @brief Borrow a contiguous vector in the native view.
datamunge_cvec_f64 view(const std::vector<double>& x) {
  return datamunge_cvec_f64_of(x.data(), x.size());
}

/// @brief Borrow matrix rows separately to retain their actual widths.
std::vector<datamunge_cvec_f64> rows(const EigMatrix& matrix) {
  std::vector<datamunge_cvec_f64> result;
  result.reserve(matrix.size());
  for (const auto& row : matrix)
    result.push_back(view(row));
  return result;
}

/// @brief Give an actual normalized vector and its quotient independent C++ ownership.
EigenPair pair(datamunge_cvec_f64 x, datamunge_algorithms_InverseDiagnostics diagnostics) {
  return {diagnostics.value, {x.data, x.data + x.size}};
}

/// @brief Retain one actual inverse-iteration boundary.
datamunge_status capture(
    void*                                   context,
    std::size_t                             iteration,
    datamunge_cvec_f64                      x,
    datamunge_algorithms_InverseDiagnostics diagnostics) noexcept {
  return base::guard([&] {
    auto& steps = *static_cast<std::vector<InverseIterationStep>*>(context);
    steps.push_back(
        {iteration, pair(x, diagnostics), diagnostics.residual, diagnostics.relative_residual});
  });
}

/// @brief Adapt borrowed inputs and own the native result during conversion.
InverseIterationRun run(
    const EigMatrix&                   matrix,
    double                             shift,
    InverseIterationOptions            options,
    const std::vector<double>&         start,
    std::vector<InverseIterationStep>* steps) {
  const auto borrowed = rows(matrix);
  NativeRun  native{};
  // The C observer streams records. The C++ trace must also fit its owning vector.
  if (steps && options.iterations >= steps->max_size())
    options.iterations = SIZE_MAX;
  base::check(datamunge_algorithms_inverse_iteration(
      {borrowed.data(), borrowed.size()},
      shift,
      {options.iterations, options.max_order, options.max_history_values},
      view(start),
      steps ? capture : nullptr,
      steps,
      &native));
  const base::Handle<NativeRun, datamunge_algorithms_InverseIterationRun_free> owner(&native);
  const auto d = native.diagnostics;
  return {
      pair(datamunge_cvec_f64_of(native.vector, native.size), d),
      d.residual,
      d.relative_residual,
      native.factorizations,
      native.solves};
}

} // namespace

namespace detail {

std::vector<double> eig_solve(EigMatrix matrix, std::vector<double> b) {
  const auto          borrowed = rows(matrix);
  std::vector<double> out(b.size());
  base::check(
      datamunge_algorithms_eig_solve({borrowed.data(), borrowed.size()}, view(b), out.data()));
  return out;
}

std::vector<double> eig_matvec(const EigMatrix& matrix, const std::vector<double>& x) {
  const auto          borrowed = rows(matrix);
  std::vector<double> out(matrix.size());
  base::check(
      datamunge_algorithms_eig_matvec({borrowed.data(), borrowed.size()}, view(x), out.data()));
  return out;
}

double eig_normalize(std::vector<double>& x) {
  return datamunge_algorithms_eig_normalize(datamunge_vec_f64_of(x.data(), x.size()));
}

} // namespace detail

EigenPair inverse_iteration(const EigMatrix& matrix, double shift, int iters) {
  if (iters < 0)
    throw std::invalid_argument("inverse iteration nonnegative count");
  return run(matrix, shift, {static_cast<std::size_t>(iters), 0, 0}, {}, nullptr).pair;
}

InverseIterationRun inverse_iteration_run(
    const EigMatrix&           matrix,
    double                     shift,
    InverseIterationOptions    options,
    const std::vector<double>& start) {
  return run(matrix, shift, options, start, nullptr);
}

InverseIterationTrace inverse_iteration_trace(
    const EigMatrix&           matrix,
    double                     shift,
    InverseIterationOptions    options,
    const std::vector<double>& start) {
  InverseIterationTrace out;
  out.run = run(matrix, shift, options, start, &out.steps);
  return out;
}

} // namespace datamunge::algorithms
