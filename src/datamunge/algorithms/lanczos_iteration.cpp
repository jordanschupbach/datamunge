/// @file lanczos_iteration.cpp
/// @brief C++ API over the C Lanczos kernel (datamunge/algorithms/lanczos_iteration.h).
#include <datamunge/algorithms/lanczos_iteration.h>
#include <datamunge/algorithms/lanczos_iteration.hpp>
#include <datamunge/base/bridge.hpp>
#include <cmath>
#include <stdexcept>
namespace datamunge::algorithms {
namespace {
/// @brief Row-major copy of @p A; a ragged matrix is rejected here, after the checks that
///        precede it (steps/shape, then finiteness of the earlier rows).
/// @param A The rows.
/// @param b The start vector.
/// @param m The step ceiling.
/// @return The dense copy (empty when the C API reports the shape error).
/// @throws std::invalid_argument On a ragged matrix.
std::vector<double> dense(const std::vector<std::vector<double>>& A, const std::vector<double>& b, int m) {
  const auto          n = A.size();
  std::vector<double> out;
  if (m < 0 || b.size() != n)
    return out;
  for (const auto& row : A) {
    if (row.size() != n)
      throw std::invalid_argument("Lanczos ragged matrix");
    for (double x : row)
      if (!std::isfinite(x))
        throw std::invalid_argument("Lanczos finite matrix");
  }
  out.reserve(n * n);
  for (const auto& row : A)
    out.insert(out.end(), row.begin(), row.end());
  return out;
}
/// @brief Converts a C result.
/// @param r The C result.
/// @return The C++ result.
LanczosResult convert(const datamunge_algorithms_LanczosResult& r) {
  LanczosResult out;
  out.alpha.assign(r.alpha, r.alpha + r.alpha_size);
  out.beta.assign(r.beta, r.beta + r.beta_size);
  out.V.reserve(r.basis_count);
  for (std::size_t i = 0; i < r.basis_count; ++i)
    out.V.emplace_back(r.basis + i * r.dimension, r.basis + (i + 1) * r.dimension);
  return out;
}
} // namespace
LanczosResult
lanczos_iteration(const std::vector<std::vector<double>>& A, const std::vector<double>& b, int m) {
  const auto                         a = dense(A, b, m);
  datamunge_algorithms_LanczosResult r{};
  base::check(datamunge_algorithms_lanczos_iteration(a.data(), A.size(), b.data(), b.size(), m, &r));
  struct Owner {
    datamunge_algorithms_LanczosResult* p;
    ~Owner() { datamunge_algorithms_LanczosResult_free(p); }
  } owner{&r};
  return convert(r);
}
LanczosTrace lanczos_trace(
    const std::vector<std::vector<double>>& A,
    const std::vector<double>&              b,
    int                                     m,
    std::size_t                             max_entries) {
  const auto                        a = dense(A, b, m);
  datamunge_algorithms_LanczosTrace t{};
  base::check(datamunge_algorithms_lanczos_trace(a.data(), A.size(), b.data(), b.size(), m, max_entries, &t));
  struct Owner {
    datamunge_algorithms_LanczosTrace* p;
    ~Owner() { datamunge_algorithms_LanczosTrace_free(p); }
  } owner{&t};
  LanczosTrace out;
  out.matrix       = A;
  out.start        = b;
  out.result       = convert(t.result);
  const auto& w    = t.work;
  out.work         = {w.matvecs, w.matrix_products, w.dot_products, w.reorth_projections, w.norm_evaluations};
  out.stop         = static_cast<LanczosStop>(t.stop);
  out.initial_norm = t.initial_norm;
  const std::size_t n = t.result.dimension;
  out.steps.reserve(t.step_count);
  for (std::size_t i = 0; i < t.step_count; ++i) {
    const auto&   s = t.steps[i];
    const double* v = t.step_vectors + i * 3 * n;
    LanczosStep   step;
    step.iteration      = s.iteration;
    step.alpha          = s.alpha;
    step.beta_previous  = s.beta_previous;
    step.residual_norm  = s.residual_norm;
    step.matrix_product = std::vector<double>(v, v + n);
    step.three_term     = std::vector<double>(v + n, v + 2 * n);
    step.residual       = std::vector<double>(v + 2 * n, v + 3 * n);
    out.steps.push_back(std::move(step));
  }
  out.projections.reserve(t.projection_count);
  for (std::size_t i = 0; i < t.projection_count; ++i)
    out.projections.push_back({t.projections[i].iteration, t.projections[i].basis_index, t.projections[i].coefficient});
  out.captured_entries = t.captured_entries;
  return out;
}
} // namespace datamunge::algorithms
