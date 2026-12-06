/// @file conjugate_gradient.cpp
/// @brief C++ ownership and callback adapters for the native iterative solvers.
#include <datamunge/algorithms/gauss_seidel.h>

#include <algorithm>
#include <datamunge/algorithms/conjugate_gradient.hpp>
#include <datamunge/algorithms/gauss_seidel.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>

namespace datamunge::algorithms {
namespace {

using Matrix = std::vector<std::vector<double>>;
using Vector = std::vector<double>;

/// @brief Borrow the individual rows without copying values or normalizing a ragged input.
std::vector<datamunge_cvec_f64> rows(const Matrix& matrix) {
  std::vector<datamunge_cvec_f64> views;
  views.reserve(matrix.size());
  for (const auto& row : matrix)
    views.push_back(datamunge_cvec_f64_of(row.data(), row.size()));
  return views;
}

/// @brief Borrow the contiguous RHS.
datamunge_cvec_f64 view(const Vector& vector) {
  return datamunge_cvec_f64_of(vector.data(), vector.size());
}

/// @brief Copy one contiguous native iterate or snapshot.
Vector copy(datamunge_cvec_f64 v) {
  return v.size ? Vector(v.data, v.data + v.size) : Vector{};
}

/// @brief Wrap an owned native solution and release its storage after copying.
IterativeSolution solution(datamunge_algorithms_IterativeSolution& s) {
  const base::
      Handle<datamunge_algorithms_IterativeSolution, datamunge_algorithms_IterativeSolution_free>
          owner(&s);
  return {s.converged, copy(datamunge_cvec_f64_of(s.x, s.x_size)), s.iterations, s.residual};
}

/// @brief Copy one actual native step into its C++ owner.
datamunge_status cg_step(
    void*                                             userdata,
    const datamunge_algorithms_ConjugateGradientStep* s) noexcept {
  return base::guard([&] {
    auto& steps = *static_cast<std::vector<ConjugateGradientStep>*>(userdata);
    steps.push_back(
        {s->iteration,
         copy(s->x),
         copy(s->r),
         copy(s->p),
         copy(s->ap),
         s->alpha,
         s->beta,
         s->recursive_residual,
         s->true_residual,
         s->has_next_direction});
  });
}

/// @brief Invoke the original C++ operator through the C borrowed-buffer contract.
datamunge_status apply_operator(
    void*         userdata,
    const double* x,
    std::size_t   n,
    double*       y,
    std::size_t*  size) noexcept {
  return base::guard([&] {
    const auto& apply  = *static_cast<const LinearOperator*>(userdata);
    const auto  result = apply(copy(datamunge_cvec_f64_of(x, n)));
    *size              = result.size();
    std::copy_n(result.begin(), std::min(n, result.size()), y);
  });
}

/// @brief Convert the owned result after the C computation has completed.
void finish_cg(datamunge_algorithms_ConjugateGradientRun& native, ConjugateGradientRun& result) {
  result.solution           = solution(native.solution);
  result.stop               = static_cast<CGStop>(native.stop);
  result.products           = native.products;
  result.initial_residual   = native.initial_residual;
  result.recursive_residual = native.recursive_residual;
}

/// @brief Run dense CG with optional observation at each completed native step.
ConjugateGradientRun
cg(const Matrix& a, const Vector& b, ConjugateGradientOptions options, bool capture) {
  const auto                                matrix = rows(a);
  ConjugateGradientRun                      result;
  datamunge_algorithms_ConjugateGradientRun native{};
  base::check(datamunge_algorithms_conjugate_gradient_dense(
      {matrix.data(), matrix.size()},
      view(b),
      {options.max_iterations, options.tolerance, options.max_trace_values},
      capture ? cg_step : nullptr,
      &result.steps,
      &native));
  finish_cg(native, result);
  return result;
}

/// @brief Run matrix-free CG with optional native step observation.
ConjugateGradientRun
cg(const LinearOperator& apply, const Vector& b, ConjugateGradientOptions options, bool capture) {
  ConjugateGradientRun                      result;
  datamunge_algorithms_ConjugateGradientRun native{};
  base::check(datamunge_algorithms_conjugate_gradient_operator(
      apply ? apply_operator : nullptr,
      const_cast<LinearOperator*>(&apply),
      view(b),
      {options.max_iterations, options.tolerance, options.max_trace_values},
      capture ? cg_step : nullptr,
      &result.steps,
      &native));
  finish_cg(native, result);
  return result;
}

/// @brief Convert the actual cumulative arithmetic work.
GaussSeidelWork gs_work(datamunge_algorithms_GaussSeidelWork w) {
  return {
      w.coordinate_updates,
      w.off_diagonal_products,
      w.divisions,
      w.residual_products,
      w.residual_evaluations};
}

/// @brief Save one actual residual in the short history.
datamunge_status gs_residual(
    void*                                        userdata,
    const datamunge_algorithms_GaussSeidelEvent* event) noexcept {
  return base::guard([&] { static_cast<Vector*>(userdata)->push_back(event->residual); });
}

/// @brief Retain one actual event in a full C++ history.
datamunge_status gs_event(
    void*                                        userdata,
    const datamunge_algorithms_GaussSeidelEvent* event) noexcept {
  return base::guard([&] {
    auto& history = *static_cast<GaussSeidelHistory*>(userdata);
    switch (event->kind) {
      case DATAMUNGE_GAUSS_SEIDEL_INITIAL:
        history.initial          = copy(event->x);
        history.initial_residual = event->residual;
        break;
      case DATAMUNGE_GAUSS_SEIDEL_COORDINATE:
        history.coordinates.push_back(
            {event->sweep,
             event->row,
             event->numerator,
             event->previous,
             event->value,
             copy(event->before),
             copy(event->x)});
        break;
      case DATAMUNGE_GAUSS_SEIDEL_SWEEP:
        history.sweeps.push_back(
            {event->sweep, copy(event->x), event->residual, gs_work(event->work)});
        break;
    }
  });
}

/// @brief Call the native stationary solver for the selected history mode.
datamunge_algorithms_GaussSeidelRun gs(
    const Matrix&                            a,
    const Vector&                            b,
    int                                      iterations,
    double                                   tolerance,
    datamunge_algorithms_GaussSeidelCapture  capture,
    std::size_t                              cap,
    datamunge_algorithms_GaussSeidelObserver observe,
    void*                                    userdata) {
  const auto                          matrix = rows(a);
  datamunge_algorithms_GaussSeidelRun native{};
  base::check(datamunge_algorithms_gauss_seidel_run(
      {matrix.data(), matrix.size()},
      view(b),
      iterations,
      tolerance,
      capture,
      cap,
      observe,
      userdata,
      &native));
  return native;
}

} // namespace

ConjugateGradientRun
conjugate_gradient_solve(const Matrix& a, const Vector& b, ConjugateGradientOptions options) {
  return cg(a, b, options, false);
}

ConjugateGradientRun
conjugate_gradient_trace(const Matrix& a, const Vector& b, ConjugateGradientOptions options) {
  return cg(a, b, options, true);
}

ConjugateGradientRun conjugate_gradient_solve(
    const LinearOperator&    apply,
    const Vector&            b,
    ConjugateGradientOptions options) {
  return cg(apply, b, options, false);
}

ConjugateGradientRun conjugate_gradient_trace(
    const LinearOperator&    apply,
    const Vector&            b,
    ConjugateGradientOptions options) {
  return cg(apply, b, options, true);
}

IterativeSolution conjugate_gradient(const Matrix& a, const Vector& b, int max_iter, double tol) {
  return conjugate_gradient_solve(a, b, {max_iter, tol, 0}).solution;
}

GaussSeidelTrace gauss_seidel_trace(
    const Matrix& a,
    const Vector& b,
    int           max_iter,
    double        tol,
    std::size_t   max_history) {
  GaussSeidelTrace result;
  auto             native =
      gs(a,
         b,
         max_iter,
         tol,
         DATAMUNGE_GAUSS_SEIDEL_RESIDUAL,
         max_history,
         gs_residual,
         &result.residuals);
  result.solution = solution(native.solution);
  return result;
}

IterativeSolution gauss_seidel(const Matrix& a, const Vector& b, int max_iter, double tol) {
  return gauss_seidel_solve(a, b, max_iter, tol).solution;
}

std::size_t gauss_seidel_history_entries(std::size_t n, int max_iter) {
  std::size_t entries = 0;
  base::check(datamunge_algorithms_gauss_seidel_history_entries(n, max_iter, &entries));
  return entries;
}

GaussSeidelRun gauss_seidel_solve(const Matrix& a, const Vector& b, int max_iter, double tol) {
  auto native = gs(a, b, max_iter, tol, DATAMUNGE_GAUSS_SEIDEL_NONE, 0, nullptr, nullptr);
  return {solution(native.solution), gs_work(native.work)};
}

GaussSeidelHistory gauss_seidel_history(
    const Matrix& a,
    const Vector& b,
    int           max_iter,
    double        tol,
    std::size_t   max_entries) {
  GaussSeidelHistory result;
  auto               native =
      gs(a, b, max_iter, tol, DATAMUNGE_GAUSS_SEIDEL_HISTORY, max_entries, gs_event, &result);
  result.run              = {solution(native.solution), gs_work(native.work)};
  result.captured_entries = native.captured_entries;
  return result;
}

Matrix laplacian_1d_matrix(std::size_t n, std::size_t cap) {
  base::check(datamunge_algorithms_laplacian_1d_matrix_check(n, cap));
  Matrix matrix(n, Vector(n));
  for (std::size_t i = 0; i < n; ++i)
    datamunge_algorithms_laplacian_1d_row(n, i, matrix[i].data());
  return matrix;
}

Vector laplacian_1d_apply(const Vector& x) {
  Vector result(x.size());
  base::check(datamunge_algorithms_laplacian_1d_apply(view(x), result.data()));
  return result;
}

Vector laplacian_1d_unit_solution(std::size_t n, std::size_t cap) {
  if (cap && n > cap)
    throw std::length_error("Laplacian: complete dimension cap");
  Vector result(n);
  base::check(datamunge_algorithms_laplacian_1d_unit_solution(n, cap, result.data()));
  return result;
}
} // namespace datamunge::algorithms
