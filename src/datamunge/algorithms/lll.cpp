/// @file lll.cpp
/// @brief C++ wrapper over the C LLL reduction (datamunge/algorithms/lll.h).
#include <datamunge/algorithms/lll.h>
#include <datamunge/algorithms/lll.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
namespace datamunge::algorithms {
namespace {
using Basis = std::vector<std::vector<long long>>;
/// @brief Row-major copy of a basis.
struct Flat {
  std::vector<long long> data;    ///< Values.
  std::size_t            rows{0}; ///< Rows.
  std::size_t            cols{0}; ///< Columns.
};
/// @brief Flattens @p basis; a ragged basis is reported after the C shape/parameter checks.
Flat flatten(const Basis& basis, double delta, std::size_t max_steps) {
  Flat f;
  f.rows = basis.size();
  f.cols = f.rows ? basis.front().size() : 0;
  for (const auto& r : basis)
    if (r.size() != f.cols) {
      base::check(datamunge_algorithms_lll_validate(f.rows, f.cols, delta, max_steps));
      throw std::invalid_argument("LLL complete rectangular basis");
    }
  f.data.reserve(f.rows * f.cols);
  for (const auto& r : basis)
    f.data.insert(f.data.end(), r.begin(), r.end());
  return f;
}
/// @brief Rebuilds a nested matrix.
template <class T>
std::vector<std::vector<T>> unflatten(const T* p, std::size_t rows, std::size_t cols) {
  std::vector<std::vector<T>> out(rows);
  for (std::size_t r = 0; r < rows; ++r)
    out[r].assign(p + r * cols, p + (r + 1) * cols);
  return out;
}
/// @brief Copies a C analysis.
LLLAnalysis from_c(const datamunge_algorithms_LLLAnalysis& a) {
  const auto  n = a.rows;
  LLLAnalysis out;
  out.basis     = unflatten(a.basis, n, a.cols);
  out.transform = unflatten(a.transform, n, n);
  if (n) {
    out.mu = unflatten(a.mu, n, n);
    out.orthogonal_squared_norms.assign(a.orthogonal_squared_norms, a.orthogonal_squared_norms + n);
  }
  out.initial_squared_norms.assign(a.initial_squared_norms, a.initial_squared_norms + n);
  out.final_squared_norms.assign(a.final_squared_norms, a.final_squared_norms + n);
  out.stop                  = static_cast<LLLStop>(a.stop);
  out.observed_size_reduced = a.observed_size_reduced;
  out.observed_lovasz       = a.observed_lovasz;
  const auto& w             = a.work;
  out.work = {w.outer_steps,     w.gram_schmidt_runs, w.dot_terms,    w.orthogonal_updates, w.size_reductions,
              w.basis_updates,   w.transform_updates, w.lovasz_tests, w.swaps,              w.row_norm_terms};
  return out;
}
} // namespace
std::vector<std::vector<long long>> lll_reduce(
    std::vector<std::vector<long long>> basis,
    double                              delta) {
  const auto             f = flatten(basis, delta, 100000);
  std::vector<long long> out(f.data.size());
  base::check(datamunge_algorithms_lll_reduce(f.data.data(), f.rows, f.cols, delta, out.data()));
  return unflatten(out.data(), f.rows, f.cols);
}
LLLAnalysis
lll_analyze(const std::vector<std::vector<long long>>& basis, double delta, std::size_t max_steps) {
  const auto f = flatten(basis, delta, max_steps);
  struct Owner {
    datamunge_algorithms_LLLAnalysis a{};
    ~Owner() { datamunge_algorithms_LLLAnalysis_free(&a); }
  } o;
  base::check(datamunge_algorithms_lll_analyze(f.data.data(), f.rows, f.cols, delta, max_steps, &o.a));
  return from_c(o.a);
}
LLLTrace lll_trace(
    const std::vector<std::vector<long long>>& basis,
    double                                     delta,
    std::size_t                                max_steps,
    std::size_t                                max_entries) {
  const auto f = flatten(basis, delta, max_steps);
  struct Owner {
    datamunge_algorithms_LLLTrace t{};
    ~Owner() { datamunge_algorithms_LLLTrace_free(&t); }
  } o;
  base::check(
      datamunge_algorithms_lll_trace(f.data.data(), f.rows, f.cols, delta, max_steps, max_entries, &o.t));
  const auto n = o.t.analysis.rows, d = o.t.analysis.cols;
  LLLTrace   out;
  out.original = unflatten(o.t.original, n, d);
  out.delta    = o.t.delta;
  out.states.reserve(o.t.state_count);
  for (std::size_t k = 0; k < o.t.state_count; ++k) {
    const auto& s = o.t.states[k];
    out.states.push_back({unflatten(s.basis, n, d), unflatten(s.transform, n, n), unflatten(s.orthogonal, n, d),
                          unflatten(s.mu, n, n), std::vector<double>(s.squared_norms, s.squared_norms + n)});
  }
  out.events.reserve(o.t.event_count);
  for (std::size_t k = 0; k < o.t.event_count; ++k) {
    const auto& e = o.t.events[k];
    out.events.push_back({static_cast<LLLEventKind>(e.kind), e.k, e.j, e.multiplier, e.projection, e.left, e.right,
                          e.passed, e.state});
  }
  out.analysis         = from_c(o.t.analysis);
  out.captured_entries = o.t.captured_entries;
  return out;
}
} // namespace datamunge::algorithms
