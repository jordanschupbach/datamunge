/// @file shoelace.cpp
/// @brief Shoelace polygon area (wrapper over datamunge/geometry/shoelace.h).
#include <datamunge/geometry/shoelace.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/shoelace.h>

/// @brief Canonical checked native producers and owned algorithm values.
namespace datamunge::geometry {
namespace {
/// @brief Run the C producer and convert its result.
ShoelaceRun run(const std::vector<Point2D>& v, const ShoelaceOptions& o, bool capture) {
  std::vector<datamunge_geometry_Point2D> cv;
  cv.reserve(v.size());
  for (const auto& p : v) cv.push_back({p.x, p.y});
  const datamunge_geometry_ShoelaceOptions co{o.max_vertices, o.max_records};
  datamunge_geometry_ShoelaceRun c{};
  base::check(datamunge_geometry_shoelace_run(cv.data(), cv.size(), &co, capture ? 1 : 0, &c));
  base::CBuffer<datamunge_geometry_ShoelaceEdge> owned(c.edges);
  ShoelaceRun r;
  r.signed_area = c.signed_area;
  r.area        = c.area;
  r.edge_terms  = c.edge_terms;
  r.edges.reserve(c.edge_count);
  for (std::size_t i = 0; i < c.edge_count; ++i)
    r.edges.push_back({c.edges[i].from, c.edges[i].to, c.edges[i].determinant, c.edges[i].signed_partial_area});
  return r;
}
} // namespace
ShoelaceRun shoelace_run(const std::vector<Point2D>& v, const ShoelaceOptions& o) {
  return run(v, o, false);
}
ShoelaceRun shoelace_trace(const std::vector<Point2D>& v, const ShoelaceOptions& o) {
  return run(v, o, true);
}
double signed_polygon_area(const std::vector<Point2D>& v) {
  return shoelace_run(v).signed_area;
}
double polygon_area(const std::vector<Point2D>& v) {
  return shoelace_run(v).area;
}
std::vector<Point2D> shoelace_regular_polygon(std::size_t n) {
  datamunge_geometry_Point2D* c = nullptr;
  base::check(datamunge_geometry_shoelace_regular_polygon(n, &c));
  base::CBuffer<datamunge_geometry_Point2D> owned(c);
  std::vector<Point2D> v;
  v.reserve(n);
  for (std::size_t i = 0; i < n; ++i) v.push_back({c[i].x, c[i].y});
  return v;
}
} // namespace datamunge::geometry
