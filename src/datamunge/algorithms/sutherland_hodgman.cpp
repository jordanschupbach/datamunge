/// @file sutherland_hodgman.cpp
/// @brief C++ API over the C Sutherland-Hodgman clipper (datamunge/algorithms/sutherland_hodgman.h).
#include <datamunge/algorithms/sutherland_hodgman.h>
#include <datamunge/algorithms/sutherland_hodgman.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
/// @brief Private invocation-local conversions.
namespace {
/// @brief Converts a C point.
Point2 point(const datamunge_algorithms_Point2D& p) {
  return {p.x, p.y};
}
/// @brief Runs the C clipper and converts its owned result.
SutherlandRun execute(
    const std::vector<Point2>& polygon,
    double                     xmin,
    double                     ymin,
    double                     xmax,
    double                     ymax,
    const SutherlandOptions&   o,
    bool                       capture) {
  std::vector<datamunge_algorithms_Point2D> in;
  in.reserve(polygon.size());
  for (const auto& [x, y] : polygon) in.push_back({x, y});
  const datamunge_algorithms_SutherlandOptions c{o.max_vertices, o.max_edge_visits, o.max_history_values};
  datamunge_algorithms_SutherlandRun t{};
  base::check(datamunge_algorithms_sutherland_hodgman_run(in.data(), in.size(), xmin, ymin, xmax, ymax, &c, capture, &t));
  struct Owner {
    datamunge_algorithms_SutherlandRun* p;
    ~Owner() { datamunge_algorithms_SutherlandRun_free(p); }
  } owner{&t};
  SutherlandRun r;
  r.polygon.reserve(t.polygon_size);
  for (std::size_t i = 0; i < t.polygon_size; ++i) r.polygon.push_back(point(t.polygon[i]));
  r.phases        = t.phases;
  r.edge_visits   = t.edge_visits;
  r.intersections = t.intersections;
  r.emissions     = t.emissions;
  r.steps.reserve(t.step_count);
  for (std::size_t i = 0; i < t.step_count; ++i) {
    const auto&    s = t.steps[i];
    SutherlandStep step{s.boundary, point(s.previous), point(s.current), s.previous_inside, s.current_inside, {}};
    for (std::size_t k = 0; k < s.emitted_count; ++k) step.emitted.push_back(point(s.emitted[k]));
    r.steps.push_back(std::move(step));
  }
  r.history.reserve(t.history_count);
  for (std::size_t i = 0; i < t.history_count; ++i) {
    const auto&     h = t.history[i];
    SutherlandPhase phase{h.boundary, {}};
    phase.after.reserve(h.count);
    for (std::size_t k = 0; k < h.count; ++k) phase.after.push_back(point(t.history_points[h.offset + k]));
    r.history.push_back(std::move(phase));
  }
  return r;
}
} // namespace
SutherlandRun sutherland_hodgman_run(
    const std::vector<Point2>& polygon,
    double                     xmin,
    double                     ymin,
    double                     xmax,
    double                     ymax,
    const SutherlandOptions&   options) {
  return execute(polygon, xmin, ymin, xmax, ymax, options, false);
}
SutherlandRun sutherland_hodgman_trace(
    const std::vector<Point2>& polygon,
    double                     xmin,
    double                     ymin,
    double                     xmax,
    double                     ymax,
    const SutherlandOptions&   options) {
  return execute(polygon, xmin, ymin, xmax, ymax, options, true);
}
std::vector<Point2> sutherland_hodgman_clip(
    const std::vector<Point2>& polygon,
    double                     xmin,
    double                     ymin,
    double                     xmax,
    double                     ymax) {
  return sutherland_hodgman_run(polygon, xmin, ymin, xmax, ymax).polygon;
}
} // namespace datamunge::algorithms
