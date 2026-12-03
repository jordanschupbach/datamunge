/// @file gjk.cpp
/// @brief Planar GJK (wrapper over datamunge/geometry/gjk.h).
#include <datamunge/geometry/gjk.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/gjk.h>

namespace datamunge::geometry {
namespace {
/// @brief Copy a C++ cloud into C records.
std::vector<datamunge_geometry_Point2D> cloud(const std::vector<Point2D>& v) {
  std::vector<datamunge_geometry_Point2D> c;
  c.reserve(v.size());
  for (const auto& p : v) c.push_back({p.x, p.y});
  return c;
}
/// @brief Convert a C point.
Point2D pt(const datamunge_geometry_Point2D& p) { return {p.x, p.y}; }
/// @brief Convert a C run.
GjkRun convert(const datamunge_geometry_GjkRun& c) {
  GjkRun r;
  r.distance = c.distance;
  r.closest  = pt(c.closest);
  for (std::size_t i = 0; i < 3; ++i) r.simplex[i] = pt(c.simplex[i]);
  r.simplex_size = c.simplex_size;
  r.stop         = static_cast<GjkStopReason>(c.stop);
  r.work         = {c.work.support_calls,      c.work.support_dots,       c.work.support_comparisons,
                    c.work.iterations,         c.work.progress_checks,    c.work.segment_reductions,
                    c.work.triangle_reductions};
  return r;
}
} // namespace

const char* gjk_stop_name(GjkStopReason reason) noexcept {
  return datamunge_geometry_gjk_stop_name(static_cast<datamunge_geometry_GjkStopReason>(reason));
}
double gjk_distance(const std::vector<Point2D>& A, const std::vector<Point2D>& B) {
  return gjk_distance_run(A, B, 100).distance;
}
GjkRun gjk_distance_run(
    const std::vector<Point2D>& A,
    const std::vector<Point2D>& B,
    std::size_t                 max_iterations) {
  const auto a = cloud(A), b = cloud(B);
  datamunge_geometry_GjkRun c{};
  base::check(datamunge_geometry_gjk_distance_run(a.data(), a.size(), b.data(), b.size(), max_iterations, &c));
  return convert(c);
}
GjkTrace gjk_distance_trace(
    const std::vector<Point2D>& A,
    const std::vector<Point2D>& B,
    std::size_t                 max_iterations,
    std::size_t                 max_records) {
  const auto a = cloud(A), b = cloud(B);
  datamunge_geometry_GjkTrace c{};
  base::check(datamunge_geometry_gjk_distance_trace(a.data(), a.size(), b.data(), b.size(), max_iterations,
                                                    max_records, &c));
  base::CBuffer<datamunge_geometry_GjkEvent> owned(c.events);
  GjkTrace result;
  result.run = convert(c.run);
  result.events.reserve(c.event_count);
  for (std::size_t i = 0; i < c.event_count; ++i) {
    const auto& s = c.events[i];
    GjkEvent e;
    e.kind      = static_cast<GjkEventKind>(s.kind);
    e.iteration = s.iteration;
    e.support_a = s.support_a;
    e.support_b = s.support_b;
    e.point     = pt(s.point);
    e.direction = pt(s.direction);
    e.value     = s.value;
    for (std::size_t k = 0; k < 3; ++k) e.simplex[k] = pt(s.simplex[k]);
    e.simplex_size = s.simplex_size;
    result.events.push_back(e);
  }
  return result;
}
std::vector<Point2D> regular_polygon(
    Point2D     center,
    double      radius,
    std::size_t sides,
    double      rotation,
    std::size_t max_vertices) {
  datamunge_geometry_Point2D* c = nullptr;
  base::check(datamunge_geometry_regular_polygon({center.x, center.y}, radius, sides, rotation, max_vertices, &c));
  base::CBuffer<datamunge_geometry_Point2D> owned(c);
  std::vector<Point2D> points;
  points.reserve(sides);
  for (std::size_t i = 0; i < sides; ++i) points.push_back(pt(c[i]));
  return points;
}
} // namespace datamunge::geometry
