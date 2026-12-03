/// @file segment_intersection.cpp
/// @brief Exact segment contact classification (wrapper over datamunge/geometry/segment_intersection.h).
#include <datamunge/geometry/segment_intersection.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/segment_intersection.h>

namespace datamunge::geometry {
namespace {
static_assert(static_cast<int>(Orientation::Collinear) == DATAMUNGE_GEOMETRY_ORIENTATION_COLLINEAR &&
              static_cast<int>(Orientation::Clockwise) == DATAMUNGE_GEOMETRY_ORIENTATION_CLOCKWISE &&
              static_cast<int>(Orientation::CounterClockwise) == DATAMUNGE_GEOMETRY_ORIENTATION_COUNTERCLOCKWISE);
static_assert(static_cast<int>(SegmentContact::None) == DATAMUNGE_GEOMETRY_SEGMENT_CONTACT_NONE &&
              static_cast<int>(SegmentContact::Point) == DATAMUNGE_GEOMETRY_SEGMENT_CONTACT_POINT &&
              static_cast<int>(SegmentContact::Overlap) == DATAMUNGE_GEOMETRY_SEGMENT_CONTACT_OVERLAP);
/// @brief Copy a C++ point into the C record.
datamunge_geometry_Point2D cp(const Point2D& p) { return {p.x, p.y}; }
/// @brief Runs the C classifier.
SegmentIntersectionRun
classify(const Point2D& p, const Point2D& q, const Point2D& r, const Point2D& s, bool construct) {
  datamunge_geometry_SegmentIntersectionRun c{};
  base::check(datamunge_geometry_segment_intersection_run(cp(p), cp(q), cp(r), cp(s), construct ? 1 : 0, &c));
  SegmentIntersectionRun out;
  out.contact           = static_cast<SegmentContact>(c.contact);
  out.orientations      = {c.orientations[0], c.orientations[1], c.orientations[2], c.orientations[3]};
  out.orientation_tests = c.orientation_tests;
  out.bounding_tests    = c.bounding_tests;
  out.first             = {c.first.x, c.first.y};
  out.second            = {c.second.x, c.second.y};
  out.point_constructed = c.point_constructed != 0;
  out.parameter         = c.parameter;
  return out;
}
} // namespace
Orientation orientation(const Point2D& a, const Point2D& b, const Point2D& c) {
  datamunge_geometry_Orientation out{};
  base::check(datamunge_geometry_orientation(cp(a), cp(b), cp(c), &out));
  return static_cast<Orientation>(out);
}
SegmentIntersectionRun
segment_intersection_run(const Point2D& p, const Point2D& q, const Point2D& r, const Point2D& s) {
  return classify(p, q, r, s, true);
}
SegmentIntersectionRun
segment_intersection_trace(const Point2D& p, const Point2D& q, const Point2D& r, const Point2D& s) {
  return classify(p, q, r, s, true);
}
bool segments_intersect(const Point2D& p, const Point2D& q, const Point2D& r, const Point2D& s) {
  return classify(p, q, r, s, false).contact != SegmentContact::None;
}
bool line_intersection_point(
    const Point2D& p,
    const Point2D& q,
    const Point2D& r,
    const Point2D& s,
    Point2D&       out) {
  int found = 0;
  datamunge_geometry_Point2D value{};
  base::check(datamunge_geometry_line_intersection_point(cp(p), cp(q), cp(r), cp(s), &found, &value));
  if (!found) return false;
  out = {value.x, value.y};
  return true;
}
bool segment_intersection_point(
    const Point2D& p,
    const Point2D& q,
    const Point2D& r,
    const Point2D& s,
    Point2D&       out) {
  auto value = classify(p, q, r, s, true);
  if (value.contact != SegmentContact::Point)
    return false;
  out = value.first;
  return true;
}
} // namespace datamunge::geometry
