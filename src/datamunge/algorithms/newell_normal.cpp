/// @file newell_normal.cpp
/// @brief C++ wrappers over the C Newell producer (datamunge/algorithms/newell_normal.h).
#include <datamunge/algorithms/newell_normal.h>
#include <datamunge/algorithms/newell_normal.hpp>
#include <datamunge/base/bridge.hpp>
static_assert(sizeof(datamunge::algorithms::Point3D) == 3 * sizeof(double));
namespace datamunge::algorithms {
namespace {
/// @brief Runs the C producer.
NewellAnalysis run(const std::vector<Point3D>& p, bool diagnostics, std::vector<datamunge_algorithms_NewellEdge>* edges,
                   std::size_t cap, NewellWidePoint* origin, std::size_t* captured) {
  datamunge_algorithms_NewellAnalysis c{};
  NewellAnalysis                      a;
  if (diagnostics)
    a.signed_plane_distances.resize(p.size());
  long double                     o[3] = {0, 0, 0};
  datamunge_algorithms_NewellEdge none{}; // non-null history sink for an empty polygon
  base::check(datamunge_algorithms_newell_analyze(p.empty() ? nullptr : p[0].data(), p.size(), cap,
                                                  edges ? (edges->empty() ? &none : edges->data()) : nullptr,
                                                  diagnostics ? a.signed_plane_distances.data() : nullptr, o, captured,
                                                  &c));
  if (origin)
    *origin = {o[0], o[1], o[2]};
  for (int k = 0; k < 3; ++k) {
    a.raw[k]          = c.raw[k];
    a.unit[k]         = c.unit[k];
    a.plane_origin[k] = c.plane_origin[k];
  }
  a.vector_area        = c.vector_area;
  a.max_plane_distance = c.max_plane_distance;
  a.has_direction      = c.has_direction;
  a.edges              = c.edges;
  return a;
}
} // namespace
Point3D newell_normal_raw(const std::vector<Point3D>& p) {
  return run(p, false, nullptr, 0, nullptr, nullptr).raw;
}
Point3D newell_normal(const std::vector<Point3D>& p) {
  return run(p, false, nullptr, 0, nullptr, nullptr).unit;
}
double newell_polygon_area(const std::vector<Point3D>& p) {
  return run(p, false, nullptr, 0, nullptr, nullptr).vector_area;
}
NewellAnalysis newell_analyze(const std::vector<Point3D>& p) {
  return run(p, true, nullptr, 0, nullptr, nullptr);
}
NewellTrace newell_trace(const std::vector<Point3D>& p, std::size_t cap) {
  std::vector<datamunge_algorithms_NewellEdge> edges(p.size());
  NewellTrace                                  t;
  t.analysis = run(p, true, &edges, cap, &t.origin, &t.captured_entries);
  t.polygon  = p;
  t.edges.reserve(edges.size());
  for (auto& e : edges) {
    NewellEdge r;
    r.index = e.index;
    r.next  = e.next;
    for (int k = 0; k < 3; ++k) {
      r.from[k]      = e.from[k];
      r.to[k]        = e.to[k];
      r.cross[k]     = e.cross[k];
      r.sum_after[k] = e.sum_after[k];
    }
    t.edges.push_back(r);
  }
  return t;
}
std::vector<NewellPolygonFixture> newell_demo_polygons() {
  std::vector<NewellPolygonFixture> out;
  for (std::size_t i = 0; i < datamunge_algorithms_newell_demo_count(); ++i) {
    const char* name = nullptr;
    double      c[12];
    std::size_t n = 0;
    base::check(datamunge_algorithms_newell_demo_polygon(i, &name, c, &n));
    NewellPolygonFixture f;
    f.name = name;
    for (std::size_t v = 0; v < n; ++v)
      f.polygon.push_back({c[3 * v], c[3 * v + 1], c[3 * v + 2]});
    out.push_back(std::move(f));
  }
  return out;
}
} // namespace datamunge::algorithms
