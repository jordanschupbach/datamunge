/// @file midpoint_circle.cpp
/// @brief C++ wrapper over the C midpoint circle (datamunge/algorithms/midpoint_circle.h).

#include <datamunge/algorithms/midpoint_circle.h>
#include <datamunge/algorithms/midpoint_circle.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Copies C points.
std::vector<CirclePoint> points_from_c(const datamunge_algorithms_CirclePoint* p, std::size_t n) {
  std::vector<CirclePoint> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    out.emplace_back(p[i].first, p[i].second);
  return out;
}
/// @brief Copies a C analysis.
MidpointCircleAnalysis from_c(const datamunge_algorithms_MidpointCircleAnalysis& a) {
  MidpointCircleAnalysis out;
  out.points          = points_from_c(a.points, a.point_count);
  out.iterations      = a.iterations;
  out.east_steps      = a.east_steps;
  out.southeast_steps = a.southeast_steps;
  return out;
}
} // namespace
std::vector<CirclePoint> midpoint_circle(int cx, int cy, int r) {
  return midpoint_circle_analyze(cx, cy, r).points;
}
MidpointCircleAnalysis midpoint_circle_analyze(int cx, int cy, int r) {
  struct Owner {
    datamunge_algorithms_MidpointCircleAnalysis a{};
    ~Owner() { datamunge_algorithms_MidpointCircleAnalysis_free(&a); }
  } o;
  base::check(datamunge_algorithms_midpoint_circle_analyze(cx, cy, r, &o.a));
  return from_c(o.a);
}
MidpointCircleTrace midpoint_circle_trace(int cx, int cy, int r, std::size_t limit) {
  struct Owner {
    datamunge_algorithms_MidpointCircleTrace t{};
    ~Owner() { datamunge_algorithms_MidpointCircleTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_midpoint_circle_trace(cx, cy, r, limit, &o.t));
  MidpointCircleTrace t;
  t.cx       = o.t.cx;
  t.cy       = o.t.cy;
  t.radius   = o.t.radius;
  t.analysis = from_c(o.t.analysis);
  t.steps.reserve(o.t.step_count);
  for (std::size_t i = 0; i < o.t.step_count; ++i) {
    const auto& s = o.t.steps[i];
    t.steps.push_back({s.x, s.y, s.d, s.east, s.x_after, s.y_after, s.d_after, s.first_point});
  }
  t.captured_entries = o.t.captured_entries;
  return t;
}
MidpointCircleStudy midpoint_circle_study(int cx, int cy, int r) {
  struct Owner {
    datamunge_algorithms_MidpointCircleStudy s{};
    ~Owner() { datamunge_algorithms_MidpointCircleStudy_free(&s); }
  } o;
  base::check(datamunge_algorithms_midpoint_circle_study(cx, cy, r, &o.s));
  MidpointCircleStudy out;
  out.analysis      = from_c(o.s.analysis);
  out.unique_points = points_from_c(o.s.unique_points, o.s.unique_count);
  out.radial_errors.assign(o.s.radial_errors, o.s.radial_errors + o.s.unique_count);
  out.duplicate_emissions  = o.s.duplicate_emissions;
  out.maximum_radial_error = o.s.maximum_radial_error;
  return out;
}
int midpoint_circle_demo_radius() {
  return datamunge_algorithms_midpoint_circle_demo_radius();
}
} // namespace datamunge::algorithms
