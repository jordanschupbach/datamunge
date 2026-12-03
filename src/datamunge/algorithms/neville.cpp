/// @file neville.cpp
/// @brief C++ wrappers over the C Neville producer (datamunge/algorithms/neville.h).
#include <datamunge/algorithms/neville.h>
#include <datamunge/algorithms/neville.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief C analysis to the C++ struct.
NevilleAnalysis convert(const datamunge_algorithms_NevilleAnalysis& a) {
  return {a.value, a.nodes, a.updates, a.widened_updates};
}
/// @brief C study to the C++ struct.
NevilleStudy convert(const datamunge_algorithms_NevilleStudy& c) {
  NevilleStudy s;
  s.xs.assign(c.xs, c.xs + c.node_count);
  s.ys.assign(c.ys, c.ys + c.node_count);
  s.query = c.query;
  s.truth = c.truth;
  s.degrees.assign(c.degrees, c.degrees + c.prefix_count);
  s.estimates.assign(c.estimates, c.estimates + c.prefix_count);
  s.absolute_errors.assign(c.absolute_errors, c.absolute_errors + c.prefix_count);
  s.successive_changes.assign(c.successive_changes, c.successive_changes + c.prefix_count);
  return s;
}
} // namespace
double neville_interpolate(const std::vector<double>& x, const std::vector<double>& y, double q) {
  return neville_analyze(x, y, q, {0, 0}).value;
}
NevilleAnalysis neville_analyze(
    const std::vector<double>& x,
    const std::vector<double>& y,
    double                     q,
    NevilleOptions             o) {
  datamunge_algorithms_NevilleAnalysis a{};
  base::check(datamunge_algorithms_neville_analyze(x.data(), x.size(), y.data(), y.size(), q, o.max_nodes, &a));
  return convert(a);
}
NevilleTrace neville_trace(
    const std::vector<double>& x,
    const std::vector<double>& y,
    double                     q,
    NevilleOptions             o) {
  datamunge_algorithms_NevilleTrace c{};
  base::check(datamunge_algorithms_neville_trace(x.data(), x.size(), y.data(), y.size(), q, o.max_nodes,
                                                 o.max_trace_entries, &c));
  struct Owner {
    datamunge_algorithms_NevilleTrace* p;
    ~Owner() { datamunge_algorithms_NevilleTrace_free(p); }
  } owner{&c};
  NevilleTrace t;
  t.xs       = x;
  t.ys       = y;
  t.query    = q;
  t.analysis = convert(c.analysis);
  t.steps.reserve(c.analysis.updates);
  for (std::size_t i = 0; i < c.analysis.updates; ++i) {
    const auto& s = c.steps[i];
    t.steps.push_back({s.degree, s.first, s.last, s.right_before, s.left_before, s.value, s.widened});
  }
  t.final_working.assign(c.final_working, c.final_working + c.analysis.nodes);
  t.captured_entries = c.captured_entries;
  return t;
}
NevilleStudy neville_cosine_study() {
  datamunge_algorithms_NevilleStudy s;
  base::check(datamunge_algorithms_neville_cosine_study(&s));
  return convert(s);
}
NevilleStudy neville_zero_sample_study() {
  datamunge_algorithms_NevilleStudy s;
  base::check(datamunge_algorithms_neville_zero_sample_study(&s));
  return convert(s);
}
} // namespace datamunge::algorithms
