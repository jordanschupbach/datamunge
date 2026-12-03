/// @file bentley_ottmann.cpp
/// @brief Bentley-Ottmann sweep (wrapper over datamunge/geometry/bentley_ottmann.h).
#include <datamunge/geometry/bentley_ottmann.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/bentley_ottmann.h>

namespace datamunge::geometry {
namespace {
/// @brief Convert a C++ point.
datamunge_geometry_Point2D cpt(const Point2D& p) { return {p.x, p.y}; }
/// @brief Copy C++ segments into C records.
std::vector<datamunge_geometry_Segment> csegs(const std::vector<Segment>& v) {
  std::vector<datamunge_geometry_Segment> c;
  c.reserve(v.size());
  for (const auto& s : v) c.push_back({cpt(s.a), cpt(s.b)});
  return c;
}
/// @brief Convert C crossings.
std::vector<SegmentIntersection> crossings(const datamunge_geometry_SegmentIntersection* p, std::size_t n) {
  std::vector<SegmentIntersection> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) out.push_back({{p[i].point.x, p[i].point.y}, p[i].first, p[i].second});
  return out;
}
} // namespace
namespace detail {
bool proper_intersection(const Point2D& A, const Point2D& B, const Point2D& C, const Point2D& D, Point2D& out) {
  datamunge_geometry_Point2D p{out.x, out.y};
  const bool hit = datamunge_geometry_proper_intersection(cpt(A), cpt(B), cpt(C), cpt(D), &p);
  if (hit) out = {p.x, p.y};
  return hit;
}
} // namespace detail
SweepResult bentley_ottmann_sweep(const std::vector<Segment>& input) {
  const auto                     c = csegs(input);
  datamunge_geometry_SweepResult r{};
  base::check(datamunge_geometry_bentley_ottmann_sweep(c.data(), c.size(), &r));
  struct Guard {
    datamunge_geometry_SweepResult* p;
    ~Guard() { datamunge_geometry_SweepResult_free(p); }
  } guard{&r};
  SweepResult out;
  out.intersections      = crossings(r.intersections, r.intersection_count);
  out.events             = r.events;
  out.intersection_tests = r.intersection_tests;
  out.max_status         = r.max_status;
  return out;
}
std::vector<Point2D> bentley_ottmann(std::vector<Segment> segs) {
  std::vector<Point2D> points;
  for (const auto& x : bentley_ottmann_sweep(segs).intersections) points.push_back(x.point);
  return points;
}
std::vector<SegmentIntersection> segment_intersections_brute(const std::vector<Segment>& segs) {
  const auto                              c = csegs(segs);
  datamunge_geometry_SegmentIntersection* p = nullptr;
  std::size_t                             n = 0;
  base::check(datamunge_geometry_segment_intersections_brute(c.data(), c.size(), &p, &n));
  base::CBuffer<datamunge_geometry_SegmentIntersection> owned(p);
  return crossings(p, n);
}
std::vector<Segment> parallel_coordinate_segments(const std::vector<double>& left, const std::vector<double>& right,
                                                  double tie_break) {
  datamunge_geometry_Segment* p = nullptr;
  base::check(datamunge_geometry_parallel_coordinate_segments(left.data(), left.size(), right.data(), right.size(),
                                                              tie_break, &p));
  base::CBuffer<datamunge_geometry_Segment> owned(p);
  std::vector<Segment>                      segs;
  segs.reserve(left.size());
  for (std::size_t i = 0; i < left.size(); ++i)
    segs.push_back({{p[i].a.x, p[i].a.y}, {p[i].b.x, p[i].b.y}});
  return segs;
}
} // namespace datamunge::geometry
