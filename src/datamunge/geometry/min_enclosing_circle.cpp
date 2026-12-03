/// @file min_enclosing_circle.cpp
/// @brief Seeded incremental enclosing circles (wrapper over datamunge/geometry/min_enclosing_circle.h).
#include <datamunge/geometry/min_enclosing_circle.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/min_enclosing_circle.h>

#include <type_traits>

namespace datamunge::geometry {
namespace {
static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D) && std::is_standard_layout_v<Point2D>);
/// @brief Borrow C++ points as C points.
const datamunge_geometry_Point2D* cpts(const std::vector<Point2D>& v) {
  return reinterpret_cast<const datamunge_geometry_Point2D*>(v.data());
}
/// @brief Copy a C++ point into the C record.
datamunge_geometry_Point2D cp(const Point2D& p) { return {p.x, p.y}; }
/// @brief Copy a C++ circle into the C record.
datamunge_geometry_Circle cc(const Circle& c) { return {cp(c.center), c.radius}; }
/// @brief Copy a C circle.
Circle from(const datamunge_geometry_Circle& c) { return {{c.center.x, c.center.y}, c.radius}; }
/// @brief Copy C points.
std::vector<Point2D> points(const datamunge_geometry_Point2D* p, std::size_t n) {
  std::vector<Point2D> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) out.push_back({p[i].x, p[i].y});
  return out;
}
/// @brief Take ownership of a C point buffer and copy it.
std::vector<Point2D> owned_points(datamunge_geometry_Point2D* p, std::size_t n) {
  const base::CBuffer<datamunge_geometry_Point2D> owned(p);
  return points(p, n);
}
} // namespace
Circle min_enclosing_circle(std::vector<Point2D> points) {
  datamunge_geometry_Circle out{};
  base::check(datamunge_geometry_min_enclosing_circle(cpts(points), points.size(), &out));
  return from(out);
}
EnclosingCircleTrace min_enclosing_circle_trace(std::vector<Point2D> input, std::size_t cap) {
  datamunge_geometry_EnclosingCircleTrace c{};
  base::check(datamunge_geometry_min_enclosing_circle_trace(cpts(input), input.size(), cap, &c));
  struct Guard {
    datamunge_geometry_EnclosingCircleTrace* p;
    ~Guard() { datamunge_geometry_EnclosingCircleTrace_free(p); }
  } guard{&c};
  EnclosingCircleTrace t;
  t.input       = points(c.input, c.count);
  t.shuffled    = points(c.shuffled, c.count);
  t.permutation.assign(c.permutation, c.permutation + c.count);
  t.initial = from(c.initial);
  t.result  = from(c.result);
  t.events.reserve(c.event_count);
  for (std::size_t i = 0; i < c.event_count; ++i) {
    const auto& e = c.events[i];
    t.events.push_back({e.depth, e.input_index, e.contained != 0, from(e.before), from(e.after)});
  }
  t.captured_entries = c.captured_entries;
  return t;
}
EnclosingCircleCheck enclosing_circle_check(Circle c, const std::vector<Point2D>& points) {
  datamunge_geometry_EnclosingCircleCheck r{};
  base::check(datamunge_geometry_enclosing_circle_check(cc(c), cpts(points), points.size(), &r));
  struct Guard {
    datamunge_geometry_EnclosingCircleCheck* p;
    ~Guard() { datamunge_geometry_EnclosingCircleCheck_free(p); }
  } guard{&r};
  EnclosingCircleCheck a;
  a.residuals.assign(r.residuals, r.residuals + r.count);
  a.outside       = r.outside;
  a.near_boundary = r.near_boundary;
  return a;
}
std::vector<Point2D> enclosing_circle_demo() {
  datamunge_geometry_Point2D* p = nullptr;
  base::check(datamunge_geometry_enclosing_circle_demo(&p));
  return owned_points(p, 80);
}
std::vector<Point2D> circle_boundary(Circle c, std::size_t segments) {
  datamunge_geometry_Point2D* p = nullptr;
  base::check(datamunge_geometry_circle_boundary(cc(c), segments, &p));
  return owned_points(p, segments + 1);
}
namespace detail {
Circle circle_from_one_point(const Point2D& p) {
  datamunge_geometry_Circle out{};
  base::check(datamunge_geometry_circle_from_one_point(cp(p), &out));
  return from(out);
}
Circle circle_from_two_points(const Point2D& a, const Point2D& b) {
  datamunge_geometry_Circle out{};
  base::check(datamunge_geometry_circle_from_two_points(cp(a), cp(b), &out));
  return from(out);
}
Circle circle_from_three_points(const Point2D& a, const Point2D& b, const Point2D& c) {
  datamunge_geometry_Circle out{};
  base::check(datamunge_geometry_circle_from_three_points(cp(a), cp(b), cp(c), &out));
  return from(out);
}
bool circle_contains(const Circle& circle, const Point2D& p) {
  int out = 0;
  base::check(datamunge_geometry_circle_contains(cc(circle), cp(p), &out));
  return out != 0;
}
} // namespace detail
} // namespace datamunge::geometry
