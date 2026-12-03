/// @file quickhull.cpp
/// @brief Exact-predicate planar Quickhull (wrapper over datamunge/geometry/quickhull.h).
#include <datamunge/geometry/quickhull.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/quickhull.h>

#include <type_traits>

namespace datamunge::geometry {
namespace {
static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D) && std::is_standard_layout_v<Point2D>);
/// @brief Frees a C result on scope exit.
struct ResultGuard {
  datamunge_geometry_QuickhullResult* p; ///< Owned result.
  ~ResultGuard() { datamunge_geometry_QuickhullResult_free(p); }
};
/// @brief Copies C points.
std::vector<Point2D> points(const datamunge_geometry_Point2D* p, std::size_t n) {
  std::vector<Point2D> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) out.push_back({p[i].x, p[i].y});
  return out;
}
/// @brief Copies a C index list.
std::vector<std::size_t> indices(const std::size_t* p, std::size_t n) {
  return n ? std::vector<std::size_t>(p, p + n) : std::vector<std::size_t>{};
}
/// @brief Runs the C producer and converts its result.
QuickhullResult solve(const std::vector<Point2D>& in, const QuickhullOptions& o, bool capture) {
  const datamunge_geometry_QuickhullOptions co{o.max_points, o.max_predicates, o.max_trace_entries};
  datamunge_geometry_QuickhullResult c{};
  base::check(datamunge_geometry_quickhull_run(reinterpret_cast<const datamunge_geometry_Point2D*>(in.data()),
                                               in.size(), &co, capture ? 1 : 0, &c));
  ResultGuard guard{&c};
  QuickhullResult r;
  r.hull   = points(c.hull, c.hull_count);
  r.points = points(c.points, c.point_count);
  r.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    r.steps.push_back({s.a, s.b, s.farthest, indices(s.candidates, s.candidate_count), indices(s.left, s.left_count),
                       indices(s.right, s.right_count)});
  }
  r.orientation_tests = c.orientation_tests;
  r.area_comparisons  = c.area_comparisons;
  r.predicates        = c.predicates;
  return r;
}
} // namespace
QuickhullResult quickhull_run(std::vector<Point2D> p, const QuickhullOptions& o) {
  return solve(p, o, false);
}
QuickhullResult quickhull_trace(std::vector<Point2D> p, const QuickhullOptions& o) {
  return solve(p, o, true);
}
std::vector<Point2D> quickhull(std::vector<Point2D> p) {
  return quickhull_run(std::move(p)).hull;
}
} // namespace datamunge::geometry
