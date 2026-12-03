/// @file polygon_triangulation.cpp
/// @brief Ear clipping (wrapper over datamunge/geometry/polygon_triangulation.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/polygon_triangulation.h>
#include <datamunge/geometry/polygon_triangulation.hpp>
namespace datamunge::geometry {
/// @brief Conversion of the C kernel result.
namespace {
static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D));
/// @brief C++ copy of a C face.
Triangle tri(const datamunge_geometry_Triangle& t) { return {t.a, t.b, t.c}; }
/// @brief Run the C kernel once and copy its owned result.
/// @param p Polygon vertices.
/// @param options Predicate and history caps.
/// @param capture Keep the candidate/clip history.
/// @return Owned faces, counters and (capture) history.
PolygonTriangulationTrace
run(const std::vector<Point2D>& p, PolygonTriangulationOptions options, bool capture) {
  const datamunge_geometry_PolygonTriangulationOptions co{options.max_predicates, options.max_trace_entries};
  datamunge_geometry_PolygonTriangulationTrace         c{};
  base::check(datamunge_geometry_triangulate_polygon_run(reinterpret_cast<const datamunge_geometry_Point2D*>(p.data()),
                                                         p.size(), &co, capture ? 1 : 0, &c));
  const base::Handle<datamunge_geometry_PolygonTriangulationTrace, datamunge_geometry_PolygonTriangulationTrace_free>
                            owned(&c);
  PolygonTriangulationTrace t;
  auto&                     r = t.run;
  r.triangles.reserve(c.triangle_count);
  for (std::size_t i = 0; i < c.triangle_count; ++i) r.triangles.push_back(tri(c.triangles[i]));
  r.reversed          = c.reversed != 0;
  r.orientations      = c.orientations;
  r.candidates        = c.candidates;
  r.containment_tests = c.containment_tests;
  t.initial_ring.assign(c.initial_ring, c.initial_ring + c.initial_ring_count);
  t.candidates.reserve(c.candidate_log_count);
  for (std::size_t i = 0; i < c.candidate_log_count; ++i) {
    const auto& e = c.candidate_log[i];
    t.candidates.push_back({e.ring_size, tri(e.triangle), e.orientation, e.containment_tests, e.has_blocker != 0,
                            e.blocker, e.clipped != 0});
  }
  t.clips.reserve(c.clip_count);
  for (std::size_t i = 0; i < c.clip_count; ++i) {
    const auto& k = c.clips[i];
    t.clips.push_back({tri(k.triangle), std::vector<std::size_t>(k.remaining, k.remaining + k.remaining_count)});
  }
  return t;
}
} // namespace
std::vector<Triangle> triangulate_polygon(const std::vector<Point2D>& p) {
  return run(p, {}, false).run.triangles;
}
PolygonTriangulationRun triangulate_polygon_run(
    const std::vector<Point2D>& p,
    PolygonTriangulationOptions options) {
  return run(p, options, false).run;
}
PolygonTriangulationTrace triangulate_polygon_trace(
    const std::vector<Point2D>& p,
    PolygonTriangulationOptions options) {
  return run(p, options, true);
}
} // namespace datamunge::geometry
