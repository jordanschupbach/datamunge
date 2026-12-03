/// @file kdtree.cpp
/// @brief Planar k-d tree (wrapper over datamunge/geometry/kdtree.h).
#include <datamunge/geometry/kdtree.hpp>

namespace datamunge::geometry {
namespace {
/// @brief Convert a C++ point.
datamunge_geometry_Point2D cpt(const Point2D& p) { return {p.x, p.y}; }
/// @brief Convert and release a C point array.
std::vector<Point2D> take(datamunge_geometry_Point2D* p, std::size_t n) {
  base::CBuffer<datamunge_geometry_Point2D> owned(p);
  std::vector<Point2D> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) out.push_back({p[i].x, p[i].y});
  return out;
}
} // namespace
KDTree2D::KDTree2D(std::vector<Point2D> points, std::size_t cap) : size_(points.size()) {
  std::vector<datamunge_geometry_Point2D> c;
  c.reserve(points.size());
  for (const auto& p : points) c.push_back(cpt(p));
  datamunge_geometry_KDTree2D* t = nullptr;
  base::check(datamunge_geometry_KDTree2D_create(c.data(), c.size(), cap, &t));
  tree_.reset(t);
}
Point2D KDTree2D::nearest(const Point2D& q) const {
  datamunge_geometry_Point2D out{};
  base::check(datamunge_geometry_KDTree2D_nearest(tree_.get(), cpt(q), &out));
  return {out.x, out.y};
}
KDNearestTrace KDTree2D::nearest_trace(const Point2D& q, std::size_t cap) const {
  datamunge_geometry_KDNearestTrace c{};
  base::check(datamunge_geometry_KDTree2D_nearest_trace(tree_.get(), cpt(q), cap, &c));
  struct Guard {
    datamunge_geometry_KDNearestTrace* p;
    ~Guard() { datamunge_geometry_KDNearestTrace_free(p); }
  } guard{&c};
  KDNearestTrace t;
  t.query          = {c.query.x, c.query.y};
  t.point          = {c.point.x, c.point.y};
  t.original_index = c.original_index;
  t.distance       = c.distance;
  t.points.reserve(c.point_count);
  for (std::size_t i = 0; i < c.point_count; ++i) t.points.push_back({c.points[i].x, c.points[i].y});
  t.work = {c.work.visited_nodes, c.work.plane_tests, c.work.pruned_subtrees};
  t.probes.reserve(c.probe_count);
  for (std::size_t i = 0; i < c.probe_count; ++i) {
    const auto& p = c.probes[i];
    t.probes.push_back({static_cast<KDProbeAction>(p.action),
                        p.original_index,
                        p.child_index,
                        p.axis,
                        p.measure,
                        p.best_index_before,
                        p.best_index_after,
                        p.best_distance_before,
                        p.best_distance_after,
                        p.explore_far});
  }
  return t;
}
std::vector<Point2D> KDTree2D::k_nearest(const Point2D& q, std::size_t k) const {
  datamunge_geometry_Point2D* p = nullptr;
  std::size_t                 n = 0;
  base::check(datamunge_geometry_KDTree2D_k_nearest(tree_.get(), cpt(q), k, &p, &n));
  return take(p, n);
}
std::vector<Point2D> KDTree2D::points_in_radius(const Point2D& q, double radius) const {
  datamunge_geometry_Point2D* p = nullptr;
  std::size_t                 n = 0;
  base::check(datamunge_geometry_KDTree2D_points_in_radius(tree_.get(), cpt(q), radius, &p, &n));
  return take(p, n);
}
} // namespace datamunge::geometry
