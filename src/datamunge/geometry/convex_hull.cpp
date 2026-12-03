/// @file convex_hull.cpp
/// @brief Andrew monotone-chain hull and Gaussian clouds (wrapper over datamunge/geometry/convex_hull.h).
#include <datamunge/geometry/convex_hull.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/convex_hull.h>

#include <type_traits>

namespace datamunge::geometry {
namespace {
static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D) && std::is_standard_layout_v<Point2D>);
static_assert(static_cast<int>(HullPass::lower) == DATAMUNGE_GEOMETRY_HULL_LOWER &&
              static_cast<int>(HullPass::upper) == DATAMUNGE_GEOMETRY_HULL_UPPER);
static_assert(static_cast<int>(HullAction::test) == DATAMUNGE_GEOMETRY_HULL_TEST &&
              static_cast<int>(HullAction::pop) == DATAMUNGE_GEOMETRY_HULL_POP &&
              static_cast<int>(HullAction::push) == DATAMUNGE_GEOMETRY_HULL_PUSH);
/// @brief Frees a C trace on scope exit.
struct TraceGuard {
  datamunge_geometry_ConvexHullTrace* p; ///< Owned trace.
  ~TraceGuard() { datamunge_geometry_ConvexHullTrace_free(p); }
};
/// @brief Runs the C kernel and converts the parts the caller asked for.
ConvexHullTrace run(const std::vector<Point2D>& points, ConvexHullOptions options, bool record) {
  const datamunge_geometry_ConvexHullOptions o{options.max_points, options.max_events};
  datamunge_geometry_ConvexHullTrace c{};
  base::check(datamunge_geometry_convex_hull_run(reinterpret_cast<const datamunge_geometry_Point2D*>(points.data()),
                                                 points.size(), &o, record ? 1 : 0, &c));
  TraceGuard guard{&c};
  ConvexHullTrace out;
  auto& a = out.analysis;
  a.hull.reserve(c.hull_count);
  a.input_indices.assign(c.input_indices, c.input_indices + c.hull_count);
  for (std::size_t i = 0; i < c.hull_count; ++i) a.hull.push_back({c.hull[i].x, c.hull[i].y});
  const auto& w = c.work;
  a.work = {w.input_points, w.distinct_points,   w.sort_comparisons, w.duplicate_comparisons,
            w.orientation_tests, w.pushes, w.pops, w.max_stack};
  if (record) {
    out.sorted.reserve(c.sorted_count);
    for (std::size_t i = 0; i < c.sorted_count; ++i)
      out.sorted.push_back({{c.sorted[i].point.x, c.sorted[i].point.y}, c.sorted[i].input_index});
    out.events.reserve(c.event_count);
    for (std::size_t i = 0; i < c.event_count; ++i) {
      const auto& e = c.events[i];
      out.events.push_back({static_cast<HullPass>(e.pass), static_cast<HullAction>(e.action), e.candidate, e.point, e.a,
                            e.b, e.turn, e.stack_size});
    }
    out.lower.assign(c.lower, c.lower + c.lower_count);
    out.upper.assign(c.upper, c.upper + c.upper_count);
  }
  return out;
}
} // namespace
std::vector<Point2D> convex_hull(std::vector<Point2D> points) {
    return run(points,{0,0},false).analysis.hull;
}
ConvexHullAnalysis convex_hull_analyze(const std::vector<Point2D>& points,ConvexHullOptions options) {
    return run(points,options,false).analysis;
}
ConvexHullTrace convex_hull_trace(const std::vector<Point2D>& points,ConvexHullOptions options) {
    return run(points,options,true);
}
std::vector<Point2D> sample_gaussian_points(std::size_t count,std::uint32_t seed,std::size_t max_points) {
  datamunge_geometry_Point2D* p = nullptr;
  base::check(datamunge_geometry_sample_gaussian_points(count, seed, max_points, &p));
  const base::CBuffer<datamunge_geometry_Point2D> owned(p);
  std::vector<Point2D> out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i) out.push_back({p[i].x, p[i].y});
  return out;
}
} // namespace datamunge::geometry
