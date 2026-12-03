/// @file
/// @brief Exact-sign symbolic-boundary Delaunay triangulation (wrapper over datamunge/geometry/delaunay.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/delaunay.h>
#include <datamunge/geometry/delaunay.hpp>
namespace datamunge::geometry {
namespace {
static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D));
static_assert(sizeof(Triangle) == sizeof(datamunge_geometry_Triangle));
/// @brief C view of the points.
const datamunge_geometry_Point2D* cpoints(const std::vector<Point2D>& p) {
  return reinterpret_cast<const datamunge_geometry_Point2D*>(p.data());
}
/// @brief Owned copy of C triangles.
std::vector<Triangle> tris(const datamunge_geometry_Triangle* t, std::size_t n) {
  std::vector<Triangle> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) out.push_back({t[i].a, t[i].b, t[i].c});
  return out;
}
/// @brief Runs the C solver and converts the result.
DelaunayTrace solve(const std::vector<Point2D>& p, bool record, std::size_t mp, std::size_t mt, std::size_t me) {
  datamunge_geometry_DelaunayTrace c{};
  base::check(datamunge_geometry_delaunay_run(cpoints(p), p.size(), record, mp, mt, me, &c));
  base::Handle<datamunge_geometry_DelaunayTrace, datamunge_geometry_DelaunayTrace_free> owned(&c);
  DelaunayTrace out;
  out.points.reserve(c.point_count);
  for (std::size_t i = 0; i < c.point_count; ++i) out.points.push_back({c.points[i].x, c.points[i].y});
  out.representatives.assign(c.representatives, c.representatives + c.representative_count);
  out.representative_for_input.assign(c.representative_for_input, c.representative_for_input + c.input_count);
  out.has_seed = c.has_seed;
  out.seed     = {c.seed.a, c.seed.b, c.seed.c};
  out.triangles = tris(c.triangles, c.triangle_count);
  out.steps.reserve(c.step_count);
  for (std::size_t k = 0; k < c.step_count; ++k) {
    const auto&       s = c.steps[k];
    DelaunayInsertion e;
    e.input_index  = s.input_index;
    e.faces_before = s.faces_before;
    e.faces_after  = s.faces_after;
    e.removed      = tris(s.removed, s.removed_count);
    e.boundary.reserve(s.boundary_count);
    for (std::size_t i = 0; i < s.boundary_count; ++i) e.boundary.emplace_back(s.boundary[i].first, s.boundary[i].second);
    e.added = tris(s.added, s.added_count);
    out.steps.push_back(std::move(e));
  }
  const auto& w = c.work;
  out.work      = {w.seed_orientation_tests, w.insertions,    w.incircle_tests, w.hull_side_tests,
                   w.removed_faces,          w.boundary_edges, w.created_faces};
  return out;
}
} // namespace
std::vector<Triangle> delaunay_triangulation(const std::vector<Point2D>& points) {
  return solve(points, false, 0, 0, 0).triangles;
}
DelaunayTrace delaunay_trace(const std::vector<Point2D>& points, std::size_t max_points, std::size_t max_tests,
                             std::size_t max_entries) {
  return solve(points, true, max_points, max_tests, max_entries);
}
DelaunayAnalysis delaunay_analyze(const std::vector<Point2D>& points, const std::vector<Triangle>& triangles,
                                  std::size_t max_tests) {
  datamunge_geometry_DelaunayAnalysis a{};
  base::check(datamunge_geometry_delaunay_analyze(cpoints(points), points.size(),
                                                  reinterpret_cast<const datamunge_geometry_Triangle*>(triangles.data()),
                                                  triangles.size(), max_tests, &a));
  return {a.distinct_points, a.used_points,  a.triangles,           a.edges,
          a.boundary_edges,  a.circle_tests, a.interior_violations, a.minimum_angle_degrees};
}
std::vector<Point2D> delaunay_uniform_cloud(std::size_t count, std::uint32_t seed, double extent,
                                           std::size_t max_points) {
  datamunge_geometry_Point2D* p = nullptr;
  base::check(datamunge_geometry_delaunay_uniform_cloud(count, seed, extent, max_points, &p));
  const base::CBuffer<datamunge_geometry_Point2D> owned(p);
  std::vector<Point2D> out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i) out.push_back({p[i].x, p[i].y});
  return out;
}
} // namespace datamunge::geometry
