/// @file lagrange.cpp
/// @brief C++ API over the C Lagrange kernels (datamunge/algorithms/lagrange.h).
#include <datamunge/algorithms/lagrange.h>
#include <datamunge/algorithms/lagrange.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts C work counters.
/// @param w The C counters.
/// @return The C++ counters.
LagrangeWork convert(const datamunge_algorithms_LagrangeWork& w) {
  return {w.terms, w.ratio_evaluations, w.term_multiplications, w.sum_additions};
}
} // namespace
double
lagrange_interpolate(const std::vector<double>& xs, const std::vector<double>& ys, double x) {
  return lagrange_analyze(xs, ys, x).value;
}
LagrangeAnalysis
lagrange_analyze(const std::vector<double>& xs, const std::vector<double>& ys, double x) {
  datamunge_algorithms_LagrangeAnalysis a{};
  base::check(datamunge_algorithms_lagrange_analyze(xs.data(), xs.size(), ys.data(), ys.size(), x, &a));
  return {a.value, convert(a.work)};
}
LagrangeTrace lagrange_trace(
    const std::vector<double>& xs,
    const std::vector<double>& ys,
    double                     x,
    std::size_t                max_entries) {
  datamunge_algorithms_LagrangeTrace t{};
  base::check(
      datamunge_algorithms_lagrange_trace(xs.data(), xs.size(), ys.data(), ys.size(), x, max_entries, &t));
  struct Owner {
    datamunge_algorithms_LagrangeTrace* p;
    ~Owner() { datamunge_algorithms_LagrangeTrace_free(p); }
  } owner{&t};
  LagrangeTrace out;
  out.xs    = xs;
  out.ys    = ys;
  out.query = x;
  out.value = t.value;
  out.work  = convert(t.work);
  out.factors.reserve(t.factor_count);
  for (std::size_t i = 0; i < t.factor_count; ++i) {
    const auto& f = t.factors[i];
    out.factors.push_back({f.term_index, f.excluded_node, f.ratio, f.term_before, f.term_after, f.widened_differences});
  }
  out.terms.reserve(t.term_count);
  for (std::size_t i = 0; i < t.term_count; ++i) {
    const auto& m = t.terms[i];
    out.terms.push_back({m.node, m.value, m.sum_before, m.sum_after});
  }
  out.captured_entries = t.captured_entries;
  return out;
}
} // namespace datamunge::algorithms
