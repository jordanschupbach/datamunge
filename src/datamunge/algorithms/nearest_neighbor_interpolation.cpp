/// @file nearest_neighbor_interpolation.cpp
/// @brief C++ wrappers over the C nearest-sample producer
///        (datamunge/algorithms/nearest_neighbor_interpolation.h).
#include <datamunge/algorithms/nearest_neighbor_interpolation.h>
#include <datamunge/algorithms/nearest_neighbor_interpolation.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
NearestNeighborInterpolant::NearestNeighborInterpolant(
    std::vector<double> xs,
    std::vector<double> ys,
    std::size_t         cap)
    : xs_(std::move(xs)), ys_(std::move(ys)) {
  base::check(datamunge_algorithms_nearest_neighbor_validate(xs_.data(), xs_.size(), ys_.data(), ys_.size(), cap));
}
double NearestNeighborInterpolant::run(double x, NearestNeighborTrace* out, std::size_t cap) const {
  if (!out) {
    double v = 0;
    base::check(datamunge_algorithms_nearest_neighbor_evaluate(xs_.data(), ys_.data(), xs_.size(), x, &v));
    return v;
  }
  datamunge_algorithms_NearestNeighborTrace c;
  base::check(datamunge_algorithms_nearest_neighbor_trace(xs_.data(), ys_.data(), xs_.size(), x, cap, &c));
  out->selected         = c.selected;
  out->route            = c.route;
  out->endpoint_tests   = c.endpoint_tests;
  out->left_distance    = c.left_distance;
  out->right_distance   = c.right_distance;
  out->captured_entries = c.captured_entries;
  out->steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    out->steps.push_back({s.lo, s.hi, s.mid, s.abscissa, s.go_right});
  }
  return c.value;
}
double NearestNeighborInterpolant::evaluate(double x) const {
  return run(x, nullptr, 0);
}
NearestNeighborTrace NearestNeighborInterpolant::trace(double x, std::size_t cap) const {
  NearestNeighborTrace t;
  t.query = x;
  t.value = run(x, &t, cap);
  t.xs    = xs_;
  t.ys    = ys_;
  return t;
}
double
nearest_neighbor_interpolate(const std::vector<double>& x, const std::vector<double>& y, double q) {
  return NearestNeighborInterpolant(x, y, 0).evaluate(q);
}
NearestNeighborDemo nearest_neighbor_demo() {
  NearestNeighborDemo d;
  d.xs.resize(9);
  d.ys.resize(9);
  datamunge_algorithms_nearest_neighbor_demo(d.xs.data(), d.ys.data());
  return d;
}
NearestNeighborStudy nearest_neighbor_demo_study(std::size_t nodes, std::size_t intervals) {
  base::check(datamunge_algorithms_nearest_neighbor_demo_study_check(nodes, intervals));
  NearestNeighborStudy s;
  s.samples.xs.resize(nodes);
  s.samples.ys.resize(nodes);
  s.queries.resize(intervals + 1);
  s.truth.resize(intervals + 1);
  s.values.resize(intervals + 1);
  s.absolute_error.resize(intervals + 1);
  base::check(datamunge_algorithms_nearest_neighbor_demo_study(
      nodes, intervals, s.samples.xs.data(), s.samples.ys.data(), s.queries.data(), s.truth.data(), s.values.data(),
      s.absolute_error.data(), &s.max_grid_error, &s.error_reference));
  return s;
}
} // namespace datamunge::algorithms
