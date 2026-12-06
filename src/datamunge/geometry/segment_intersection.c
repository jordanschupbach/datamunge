/** @file segment_intersection.c
 *  @brief One exact four-predicate classifier and optional approximate determinant-quotient construction. */
#include <datamunge/geometry/segment_intersection.h>

#include <datamunge/geometry/orientation.h>

#include <float.h>
#include <math.h>
#include <string.h>

/** @brief Lexicographic order respecting represented equality. */
static int si_less(datamunge_geometry_Point2D a, datamunge_geometry_Point2D b) {
  return a.x != b.x ? a.x < b.x : a.y < b.y;
}

/** @brief Closed box membership for a point already known collinear. */
static int si_within(datamunge_geometry_Point2D p, datamunge_geometry_Point2D x, datamunge_geometry_Point2D q) {
  const double minx = q.x < p.x ? q.x : p.x, maxx = p.x < q.x ? q.x : p.x;
  const double miny = q.y < p.y ? q.y : p.y, maxy = p.y < q.y ? q.y : p.y;
  return x.x >= minx && x.x <= maxx && x.y >= miny && x.y <= maxy;
}

/** @brief std::lerp for long double, per the P0811R3 reference algorithm. */
static long double si_lerp(long double a, long double b, long double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const long double x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/** @brief Finite double point at widened parameter @p t on line pq. */
static datamunge_status si_point(datamunge_geometry_Point2D p, datamunge_geometry_Point2D q, long double t,
                                 datamunge_geometry_Point2D* out) {
  const long double px = p.x, qx = q.x, py = p.y, qy = q.y;
  const long double x = si_lerp(px, qx, t);
  const long double y = si_lerp(py, qy, t);
  const long double abs_x = fabsl(x), abs_y = fabsl(y);
  if (!isfinite(x) || !isfinite(y) || abs_x > DBL_MAX || abs_y > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "line intersection: finite coordinate range");
  out->x = (double)x;
  out->y = (double)y;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_orientation(datamunge_geometry_Point2D a, datamunge_geometry_Point2D b,
                                                datamunge_geometry_Point2D c, datamunge_geometry_Orientation* out) {
  int sign = 0;
  DATAMUNGE_TRY(datamunge_geometry_orientation_sign(a, b, c, &sign));
  *out = sign > 0   ? DATAMUNGE_GEOMETRY_ORIENTATION_COUNTERCLOCKWISE
         : sign < 0 ? DATAMUNGE_GEOMETRY_ORIENTATION_CLOCKWISE
                    : DATAMUNGE_GEOMETRY_ORIENTATION_COLLINEAR;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_segment_intersection_run(datamunge_geometry_Point2D p,
                                                             datamunge_geometry_Point2D q,
                                                             datamunge_geometry_Point2D r,
                                                             datamunge_geometry_Point2D s, int construct,
                                                             datamunge_geometry_SegmentIntersectionRun* out) {
  memset(out, 0, sizeof *out);
  int* o = out->orientations;
  DATAMUNGE_TRY(datamunge_geometry_orientation_sign(p, q, r, &o[0]));
  DATAMUNGE_TRY(datamunge_geometry_orientation_sign(p, q, s, &o[1]));
  DATAMUNGE_TRY(datamunge_geometry_orientation_sign(r, s, p, &o[2]));
  DATAMUNGE_TRY(datamunge_geometry_orientation_sign(r, s, q, &o[3]));
  out->orientation_tests = 4;
  if (o[0] * o[1] < 0 && o[2] * o[3] < 0) {
    out->contact = DATAMUNGE_GEOMETRY_SEGMENT_CONTACT_POINT;
    if (construct) {
      long double ratio = 0;
      DATAMUNGE_TRY(datamunge_geometry_cross_difference_ratio(p, r, s, r, p, q, s, r, &ratio));
      const long double lo = ratio < 0.0L ? 0.0L : ratio; /* std::clamp(ratio, 0, 1) */
      out->parameter = 1.0L < lo ? 1.0L : lo;
      datamunge_geometry_Point2D x;
      DATAMUNGE_TRY(si_point(p, q, out->parameter, &x));
      out->first = out->second = x;
      out->point_constructed = 1;
    }
    return DATAMUNGE_OK;
  }
  if (o[0] == 0 && o[1] == 0 && o[2] == 0 && o[3] == 0) {
    const datamunge_geometry_Point2D lo = si_less(p, q) ? p : q, hi = si_less(p, q) ? q : p,
                                     left = si_less(r, s) ? r : s, right = si_less(r, s) ? s : r;
    const datamunge_geometry_Point2D begin = si_less(lo, left) ? left : lo, end = si_less(hi, right) ? hi : right;
    ++out->bounding_tests;
    if (si_less(end, begin)) return DATAMUNGE_OK;
    out->contact = si_less(begin, end) ? DATAMUNGE_GEOMETRY_SEGMENT_CONTACT_OVERLAP : DATAMUNGE_GEOMETRY_SEGMENT_CONTACT_POINT;
    out->first = begin;
    out->second = end;
    out->point_constructed = 1;
    return DATAMUNGE_OK;
  }
  const datamunge_geometry_Point2D candidates[4] = {r, s, p, q};
  for (size_t i = 0; i < 4; ++i)
    if (o[i] == 0) {
      ++out->bounding_tests;
      if (i < 2 ? si_within(p, candidates[i], q) : si_within(r, candidates[i], s)) {
        out->contact = DATAMUNGE_GEOMETRY_SEGMENT_CONTACT_POINT;
        out->first = out->second = candidates[i];
        out->point_constructed = 1;
        return DATAMUNGE_OK;
      }
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_line_intersection_point(datamunge_geometry_Point2D p, datamunge_geometry_Point2D q,
                                                            datamunge_geometry_Point2D r, datamunge_geometry_Point2D s,
                                                            int* found, datamunge_geometry_Point2D* out) {
  *found = 0;
  int sign = 0;
  DATAMUNGE_TRY(datamunge_geometry_cross_difference_sign(p, q, s, r, &sign));
  if (!sign) return DATAMUNGE_OK;
  long double t = 0;
  DATAMUNGE_TRY(datamunge_geometry_cross_difference_ratio(p, r, s, r, p, q, s, r, &t));
  datamunge_geometry_Point2D value;
  DATAMUNGE_TRY(si_point(p, q, t, &value));
  *out = value;
  *found = 1;
  return DATAMUNGE_OK;
}
