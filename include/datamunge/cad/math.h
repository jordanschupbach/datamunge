// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/** @file math.h
 *  @brief Binary64 CAD geometry, fixed and dense matrices, and scalar numerical methods.
 */
#ifndef DATAMUNGE_CAD_C_MATH_H
#define DATAMUNGE_CAD_C_MATH_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <float.h>
#include <math.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Pi in radians. */
#define DATAMUNGE_CAD_MATH_PI 3.14159265358979323846
/** @brief Default linear tolerance in model units. */
#define DATAMUNGE_CAD_MATH_LINEAR_TOL 1e-7
/** @brief Default angular tolerance in radians. */
#define DATAMUNGE_CAD_MATH_ANGULAR_TOL 1e-9
/** @brief Default relative tolerance on scale-dependent quantities. */
#define DATAMUNGE_CAD_MATH_RELATIVE_TOL 1e-12

/** @brief Returns the square of x. */
DATAMUNGE_C_INLINE double datamunge_cad_square(double x) {
  return x * x;
}

/** @brief Clamps x to an inclusive interval. */
DATAMUNGE_C_INLINE double datamunge_cad_clamp(double x, double lo, double hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}

/** @brief Converts degrees to radians. */
DATAMUNGE_C_INLINE double datamunge_cad_deg_to_rad(double value) {
  return value * (DATAMUNGE_CAD_MATH_PI / 180.0);
}

/** @brief Converts radians to degrees. */
DATAMUNGE_C_INLINE double datamunge_cad_rad_to_deg(double value) {
  return value * (180.0 / DATAMUNGE_CAD_MATH_PI);
}

/** @brief A 2D point or direction. */
typedef struct datamunge_cad_Vec2d {
  double x; /**< X component. */
  double y; /**< Y component. */
} datamunge_cad_Vec2d;

/** @brief Negates vector components. */
DATAMUNGE_C_INLINE datamunge_cad_Vec2d datamunge_cad_Vec2d_negate(datamunge_cad_Vec2d a) {
  const datamunge_cad_Vec2d value = {-a.x, -a.y};
  return value;
}

/** @brief Adds vector components. */
DATAMUNGE_C_INLINE datamunge_cad_Vec2d
datamunge_cad_Vec2d_add(datamunge_cad_Vec2d a, datamunge_cad_Vec2d b) {
  const datamunge_cad_Vec2d value = {a.x + b.x, a.y + b.y};
  return value;
}

/** @brief Subtracts vector components. */
DATAMUNGE_C_INLINE datamunge_cad_Vec2d
datamunge_cad_Vec2d_subtract(datamunge_cad_Vec2d a, datamunge_cad_Vec2d b) {
  const datamunge_cad_Vec2d value = {a.x - b.x, a.y - b.y};
  return value;
}

/** @brief Scales vector components. */
DATAMUNGE_C_INLINE datamunge_cad_Vec2d datamunge_cad_Vec2d_scale(datamunge_cad_Vec2d a, double s) {
  const datamunge_cad_Vec2d value = {a.x * s, a.y * s};
  return value;
}

/** @brief Divides vector components. */
DATAMUNGE_C_INLINE datamunge_cad_Vec2d datamunge_cad_Vec2d_divide(datamunge_cad_Vec2d a, double s) {
  const datamunge_cad_Vec2d value = {a.x / s, a.y / s};
  return value;
}

/** @brief Returns the dot product. */
DATAMUNGE_C_INLINE double datamunge_cad_Vec2d_dot(datamunge_cad_Vec2d a, datamunge_cad_Vec2d b) {
  return a.x * b.x + a.y * b.y;
}

/** @brief Returns the squared Euclidean length. */
DATAMUNGE_C_INLINE double datamunge_cad_Vec2d_length_squared(datamunge_cad_Vec2d a) {
  return datamunge_cad_Vec2d_dot(a, a);
}

/** @brief Returns the Euclidean length. */
DATAMUNGE_C_INLINE double datamunge_cad_Vec2d_length(datamunge_cad_Vec2d a) {
  return sqrt(datamunge_cad_Vec2d_length_squared(a));
}

/** @brief Returns a unit vector in the same direction, or zero for a nonpositive length. */
DATAMUNGE_C_INLINE datamunge_cad_Vec2d datamunge_cad_Vec2d_normalized(datamunge_cad_Vec2d a) {
  const double              length = datamunge_cad_Vec2d_length(a);
  const datamunge_cad_Vec2d zero   = {0.0, 0.0};
  return length > 0.0 ? datamunge_cad_Vec2d_divide(a, length) : zero;
}

/** @brief A 3D point or direction. */
typedef struct datamunge_cad_Vec3d {
  double x; /**< X component. */
  double y; /**< Y component. */
  double z; /**< Z component. */
} datamunge_cad_Vec3d;

/** @brief Negates vector components. */
DATAMUNGE_C_INLINE datamunge_cad_Vec3d datamunge_cad_Vec3d_negate(datamunge_cad_Vec3d a) {
  const datamunge_cad_Vec3d value = {-a.x, -a.y, -a.z};
  return value;
}

/** @brief Adds vector components. */
DATAMUNGE_C_INLINE datamunge_cad_Vec3d
datamunge_cad_Vec3d_add(datamunge_cad_Vec3d a, datamunge_cad_Vec3d b) {
  const datamunge_cad_Vec3d value = {a.x + b.x, a.y + b.y, a.z + b.z};
  return value;
}

/** @brief Subtracts vector components. */
DATAMUNGE_C_INLINE datamunge_cad_Vec3d
datamunge_cad_Vec3d_subtract(datamunge_cad_Vec3d a, datamunge_cad_Vec3d b) {
  const datamunge_cad_Vec3d value = {a.x - b.x, a.y - b.y, a.z - b.z};
  return value;
}

/** @brief Scales vector components. */
DATAMUNGE_C_INLINE datamunge_cad_Vec3d datamunge_cad_Vec3d_scale(datamunge_cad_Vec3d a, double s) {
  const datamunge_cad_Vec3d value = {a.x * s, a.y * s, a.z * s};
  return value;
}

/** @brief Divides vector components. */
DATAMUNGE_C_INLINE datamunge_cad_Vec3d datamunge_cad_Vec3d_divide(datamunge_cad_Vec3d a, double s) {
  const datamunge_cad_Vec3d value = {a.x / s, a.y / s, a.z / s};
  return value;
}

/** @brief Returns the dot product. */
DATAMUNGE_C_INLINE double datamunge_cad_Vec3d_dot(datamunge_cad_Vec3d a, datamunge_cad_Vec3d b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

/** @brief Returns the squared Euclidean length. */
DATAMUNGE_C_INLINE double datamunge_cad_Vec3d_length_squared(datamunge_cad_Vec3d a) {
  return datamunge_cad_Vec3d_dot(a, a);
}

/** @brief Returns the Euclidean length. */
DATAMUNGE_C_INLINE double datamunge_cad_Vec3d_length(datamunge_cad_Vec3d a) {
  return sqrt(datamunge_cad_Vec3d_length_squared(a));
}

/** @brief Returns a unit vector in the same direction, or zero for a nonpositive length. */
DATAMUNGE_C_INLINE datamunge_cad_Vec3d datamunge_cad_Vec3d_normalized(datamunge_cad_Vec3d a) {
  const double              length = datamunge_cad_Vec3d_length(a);
  const datamunge_cad_Vec3d zero   = {0.0, 0.0, 0.0};
  return length > 0.0 ? datamunge_cad_Vec3d_divide(a, length) : zero;
}

/** @brief A homogeneous point for rational geometry. */
typedef struct datamunge_cad_Vec4d {
  double x; /**< X component. */
  double y; /**< Y component. */
  double z; /**< Z component. */
  double w; /**< W component. */
} datamunge_cad_Vec4d;

/** @brief Adds vector components. */
DATAMUNGE_C_INLINE datamunge_cad_Vec4d
datamunge_cad_Vec4d_add(datamunge_cad_Vec4d a, datamunge_cad_Vec4d b) {
  const datamunge_cad_Vec4d value = {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
  return value;
}

/** @brief Subtracts vector components. */
DATAMUNGE_C_INLINE datamunge_cad_Vec4d
datamunge_cad_Vec4d_subtract(datamunge_cad_Vec4d a, datamunge_cad_Vec4d b) {
  const datamunge_cad_Vec4d value = {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w};
  return value;
}

/** @brief Scales vector components. */
DATAMUNGE_C_INLINE datamunge_cad_Vec4d datamunge_cad_Vec4d_scale(datamunge_cad_Vec4d a, double s) {
  const datamunge_cad_Vec4d value = {a.x * s, a.y * s, a.z * s, a.w * s};
  return value;
}

/** @brief Divides vector components. */
DATAMUNGE_C_INLINE datamunge_cad_Vec4d datamunge_cad_Vec4d_divide(datamunge_cad_Vec4d a, double s) {
  const datamunge_cad_Vec4d value = {a.x / s, a.y / s, a.z / s, a.w / s};
  return value;
}

/** @brief Returns the signed area of the parallelogram spanned by two planar vectors. */
DATAMUNGE_C_INLINE double datamunge_cad_Vec2d_cross(datamunge_cad_Vec2d a, datamunge_cad_Vec2d b) {
  return a.x * b.y - a.y * b.x;
}

/** @brief Rotates a planar vector a quarter turn counterclockwise. */
DATAMUNGE_C_INLINE datamunge_cad_Vec2d datamunge_cad_Vec2d_perp(datamunge_cad_Vec2d a) {
  const datamunge_cad_Vec2d value = {-a.y, a.x};
  return value;
}

/** @brief Returns the three-dimensional cross product. */
DATAMUNGE_C_INLINE datamunge_cad_Vec3d
datamunge_cad_Vec3d_cross(datamunge_cad_Vec3d a, datamunge_cad_Vec3d b) {
  const datamunge_cad_Vec3d value = {
      a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
  return value;
}

/** @brief Returns a perpendicular unit vector using the least-aligned coordinate axis. */
DATAMUNGE_C_API datamunge_cad_Vec3d datamunge_cad_Vec3d_any_perpendicular(datamunge_cad_Vec3d a);

/** @brief Returns the signed volume a dot (b cross c). */
DATAMUNGE_C_INLINE double
datamunge_cad_scalar_triple(datamunge_cad_Vec3d a, datamunge_cad_Vec3d b, datamunge_cad_Vec3d c) {
  return datamunge_cad_Vec3d_dot(a, datamunge_cad_Vec3d_cross(b, c));
}

/** @brief Creates a homogeneous point by multiplying Euclidean coordinates by the weight. */
DATAMUNGE_C_INLINE datamunge_cad_Vec4d
datamunge_cad_Vec4d_from_weighted(datamunge_cad_Vec3d a, double weight) {
  const datamunge_cad_Vec4d value = {a.x * weight, a.y * weight, a.z * weight, weight};
  return value;
}

/** @brief Borrows the weighted coordinates as a 3D value. */
DATAMUNGE_C_INLINE datamunge_cad_Vec3d datamunge_cad_Vec4d_weighted(datamunge_cad_Vec4d a) {
  const datamunge_cad_Vec3d value = {a.x, a.y, a.z};
  return value;
}

/** @brief Divides out the weight, returning the origin for zero weight. */
DATAMUNGE_C_INLINE datamunge_cad_Vec3d datamunge_cad_Vec4d_project(datamunge_cad_Vec4d a) {
  const datamunge_cad_Vec3d zero = {0.0, 0.0, 0.0};
  return a.w != 0.0 ? datamunge_cad_Vec3d_divide(datamunge_cad_Vec4d_weighted(a), a.w) : zero;
}

/** @brief Distance, angular, and scale-relative tolerances. */
typedef struct datamunge_cad_Tolerance {
  double linear;   /**< Absolute distance tolerance. */
  double angular;  /**< Angular tolerance for unit directions. */
  double relative; /**< Relative tolerance for scale-dependent quantities. */
} datamunge_cad_Tolerance;

/** @brief Tests whether a scalar is zero within the linear tolerance. */
DATAMUNGE_C_INLINE int datamunge_cad_Tolerance_is_zero(datamunge_cad_Tolerance t, double x) {
  return fabs(x) <= t.linear;
}

/** @brief Tests scalar equality using the linear tolerance. */
DATAMUNGE_C_INLINE int
datamunge_cad_Tolerance_same_scalar(datamunge_cad_Tolerance t, double a, double b) {
  return datamunge_cad_Tolerance_is_zero(t, a - b);
}

/** @brief Tests distance between planar points against the linear tolerance. */
DATAMUNGE_C_INLINE int datamunge_cad_Tolerance_same_point2d(
    datamunge_cad_Tolerance t,
    datamunge_cad_Vec2d     a,
    datamunge_cad_Vec2d     b) {
  return datamunge_cad_Vec2d_length_squared(datamunge_cad_Vec2d_subtract(a, b)) <=
         t.linear * t.linear;
}

/** @brief Tests distance between spatial points against the linear tolerance. */
DATAMUNGE_C_INLINE int datamunge_cad_Tolerance_same_point3d(
    datamunge_cad_Tolerance t,
    datamunge_cad_Vec3d     a,
    datamunge_cad_Vec3d     b) {
  return datamunge_cad_Vec3d_length_squared(datamunge_cad_Vec3d_subtract(a, b)) <=
         t.linear * t.linear;
}

/** @brief Tests parallelism of unit directions, allowing either orientation. */
DATAMUNGE_C_INLINE int datamunge_cad_Tolerance_parallel_direction(
    datamunge_cad_Tolerance t,
    datamunge_cad_Vec3d     a,
    datamunge_cad_Vec3d     b) {
  return datamunge_cad_Vec3d_length(datamunge_cad_Vec3d_cross(a, b)) <= t.angular;
}

/** @brief Tests whether two unit vectors point in the same direction. */
DATAMUNGE_C_INLINE int datamunge_cad_Tolerance_same_direction(
    datamunge_cad_Tolerance t,
    datamunge_cad_Vec3d     a,
    datamunge_cad_Vec3d     b) {
  return datamunge_cad_Tolerance_parallel_direction(t, a, b) && datamunge_cad_Vec3d_dot(a, b) > 0.0;
}

/** @brief Tests equality with the sum of the linear tolerance and a scale-relative allowance. */
DATAMUNGE_C_INLINE int
datamunge_cad_Tolerance_same_relative(datamunge_cad_Tolerance t, double a, double b, double scale) {
  return fabs(a - b) <= t.linear + t.relative * fabs(scale);
}

/** @brief Closed real interval with binary64 endpoints. */
typedef struct datamunge_cad_Interval {
  double lo; /**< Lower endpoint. */
  double hi; /**< Upper endpoint. An interval is empty when hi is below lo. */
} datamunge_cad_Interval;

/** @brief Returns the empty interval used to accumulate bounds. */
DATAMUNGE_C_INLINE datamunge_cad_Interval datamunge_cad_Interval_empty(void) {
  const datamunge_cad_Interval value = {DBL_MAX, -DBL_MAX};
  return value;
}

/** @brief Returns whether the interval is empty. */
DATAMUNGE_C_INLINE int datamunge_cad_Interval_is_empty(datamunge_cad_Interval a) {
  return a.lo > a.hi;
}

/** @brief Returns the midpoint. */
DATAMUNGE_C_INLINE double datamunge_cad_Interval_mid(datamunge_cad_Interval a) {
  return 0.5 * (a.lo + a.hi);
}

/** @brief Returns upper endpoint minus lower endpoint. */
DATAMUNGE_C_INLINE double datamunge_cad_Interval_width(datamunge_cad_Interval a) {
  return a.hi - a.lo;
}

/** @brief Tests whether a value lies inside the inclusive endpoints. */
DATAMUNGE_C_INLINE int datamunge_cad_Interval_contains(datamunge_cad_Interval a, double x) {
  return x >= a.lo && x <= a.hi;
}

/** @brief Tests whether both inclusive bounds overlap. */
DATAMUNGE_C_INLINE int datamunge_cad_Interval_overlaps(
    datamunge_cad_Interval a,
    datamunge_cad_Interval b) {
  return a.lo <= b.hi && b.lo <= a.hi;
}

/** @brief Expands an interval to include a point. */
DATAMUNGE_C_INLINE void datamunge_cad_Interval_expand_point(datamunge_cad_Interval* a, double x) {
  if (x < a->lo)
    a->lo = x;
  if (x > a->hi)
    a->hi = x;
}

/** @brief Expands an interval to include another interval's bounds. */
DATAMUNGE_C_INLINE void datamunge_cad_Interval_expand(
    datamunge_cad_Interval* a,
    datamunge_cad_Interval  b) {
  if (b.lo < a->lo)
    a->lo = b.lo;
  if (b.hi > a->hi)
    a->hi = b.hi;
}

/** @brief Returns an interval expanded by pad at each end. */
DATAMUNGE_C_INLINE datamunge_cad_Interval
datamunge_cad_Interval_padded(datamunge_cad_Interval a, double pad) {
  const datamunge_cad_Interval value = {a.lo - pad, a.hi + pad};
  return value;
}

/** @brief Adds two closed intervals. */
DATAMUNGE_C_INLINE datamunge_cad_Interval
datamunge_cad_Interval_add(datamunge_cad_Interval a, datamunge_cad_Interval b) {
  const datamunge_cad_Interval value = {a.lo + b.lo, a.hi + b.hi};
  return value;
}

/** @brief Subtracts two closed intervals. */
DATAMUNGE_C_INLINE datamunge_cad_Interval
datamunge_cad_Interval_subtract(datamunge_cad_Interval a, datamunge_cad_Interval b) {
  const datamunge_cad_Interval value = {a.lo - b.hi, a.hi - b.lo};
  return value;
}

/** @brief Multiplies two closed intervals using all four corner products. */
DATAMUNGE_C_API datamunge_cad_Interval
datamunge_cad_Interval_multiply(datamunge_cad_Interval a, datamunge_cad_Interval b);

/** @brief Axis-aligned bounding box represented by one interval per coordinate. */
typedef struct datamunge_cad_Box3d {
  datamunge_cad_Interval x; /**< X bounds. */
  datamunge_cad_Interval y; /**< Y bounds. */
  datamunge_cad_Interval z; /**< Z bounds. */
} datamunge_cad_Box3d;

/** @brief Returns an empty box suitable for accumulating bounds. */
DATAMUNGE_C_INLINE datamunge_cad_Box3d datamunge_cad_Box3d_empty(void) {
  const datamunge_cad_Interval empty = datamunge_cad_Interval_empty();
  const datamunge_cad_Box3d    box   = {empty, empty, empty};
  return box;
}

/** @brief Tests whether any axis interval is empty. */
DATAMUNGE_C_INLINE int datamunge_cad_Box3d_is_empty(datamunge_cad_Box3d box) {
  return datamunge_cad_Interval_is_empty(box.x) || datamunge_cad_Interval_is_empty(box.y) ||
         datamunge_cad_Interval_is_empty(box.z);
}

/** @brief Expands the box to bound a point. */
DATAMUNGE_C_INLINE void datamunge_cad_Box3d_expand_point(
    datamunge_cad_Box3d* box,
    datamunge_cad_Vec3d  point) {
  datamunge_cad_Interval_expand_point(&box->x, point.x);
  datamunge_cad_Interval_expand_point(&box->y, point.y);
  datamunge_cad_Interval_expand_point(&box->z, point.z);
}

/** @brief Expands the box to bound another box. */
DATAMUNGE_C_INLINE void datamunge_cad_Box3d_expand(
    datamunge_cad_Box3d* box,
    datamunge_cad_Box3d  other) {
  datamunge_cad_Interval_expand(&box->x, other.x);
  datamunge_cad_Interval_expand(&box->y, other.y);
  datamunge_cad_Interval_expand(&box->z, other.z);
}

/** @brief Tests overlap of two boxes with inclusive endpoints on every axis. */
DATAMUNGE_C_INLINE int datamunge_cad_Box3d_overlaps(
    datamunge_cad_Box3d box,
    datamunge_cad_Box3d other) {
  return datamunge_cad_Interval_overlaps(box.x, other.x) &&
         datamunge_cad_Interval_overlaps(box.y, other.y) &&
         datamunge_cad_Interval_overlaps(box.z, other.z);
}

/** @brief Tests overlap after adding pad to both ends of each interval of box. */
DATAMUNGE_C_INLINE int datamunge_cad_Box3d_overlaps_padded(
    datamunge_cad_Box3d box,
    datamunge_cad_Box3d other,
    double              pad) {
  return datamunge_cad_Interval_overlaps(datamunge_cad_Interval_padded(box.x, pad), other.x) &&
         datamunge_cad_Interval_overlaps(datamunge_cad_Interval_padded(box.y, pad), other.y) &&
         datamunge_cad_Interval_overlaps(datamunge_cad_Interval_padded(box.z, pad), other.z);
}

/** @brief Returns the corner with the lowest coordinate on each axis. */
DATAMUNGE_C_INLINE datamunge_cad_Vec3d datamunge_cad_Box3d_min(datamunge_cad_Box3d box) {
  const datamunge_cad_Vec3d value = {box.x.lo, box.y.lo, box.z.lo};
  return value;
}

/** @brief Returns the corner with the highest coordinate on each axis. */
DATAMUNGE_C_INLINE datamunge_cad_Vec3d datamunge_cad_Box3d_max(datamunge_cad_Box3d box) {
  const datamunge_cad_Vec3d value = {box.x.hi, box.y.hi, box.z.hi};
  return value;
}

/** @brief Returns the midpoint on each axis. */
DATAMUNGE_C_INLINE datamunge_cad_Vec3d datamunge_cad_Box3d_center(datamunge_cad_Box3d box) {
  const datamunge_cad_Vec3d value = {
      datamunge_cad_Interval_mid(box.x),
      datamunge_cad_Interval_mid(box.y),
      datamunge_cad_Interval_mid(box.z)};
  return value;
}

/** @brief Returns the side length on each axis. */
DATAMUNGE_C_INLINE datamunge_cad_Vec3d datamunge_cad_Box3d_extent(datamunge_cad_Box3d box) {
  const datamunge_cad_Vec3d value = {
      datamunge_cad_Interval_width(box.x),
      datamunge_cad_Interval_width(box.y),
      datamunge_cad_Interval_width(box.z)};
  return value;
}

/** @brief Returns the length of the space diagonal. */
DATAMUNGE_C_INLINE double datamunge_cad_Box3d_diagonal(datamunge_cad_Box3d box) {
  return datamunge_cad_Vec3d_length(datamunge_cad_Box3d_extent(box));
}

/** @brief A row-major 3 by 3 matrix. */
typedef struct datamunge_cad_Mat3d {
  double m[3][3]; /**< Elements in row and column order. */
} datamunge_cad_Mat3d;

/** @brief A row-major 4 by 4 matrix. */
typedef struct datamunge_cad_Mat4d {
  double m[4][4]; /**< Elements in row and column order. */
} datamunge_cad_Mat4d;

/** @brief Returns a zero 3 by 3 matrix. */
DATAMUNGE_C_API datamunge_cad_Mat3d datamunge_cad_Mat3d_zero(void);

/** @brief Constructs a 3 by 3 matrix from column vectors. */
DATAMUNGE_C_API datamunge_cad_Mat3d datamunge_cad_Mat3d_from_columns(
    datamunge_cad_Vec3d c0,
    datamunge_cad_Vec3d c1,
    datamunge_cad_Vec3d c2);

/** @brief Constructs a 3 by 3 matrix from row vectors. */
DATAMUNGE_C_API datamunge_cad_Mat3d datamunge_cad_Mat3d_from_rows(
    datamunge_cad_Vec3d r0,
    datamunge_cad_Vec3d r1,
    datamunge_cad_Vec3d r2);

/** @brief Returns a right-handed axis-angle rotation, with angle in radians. */
DATAMUNGE_C_API datamunge_cad_Mat3d
datamunge_cad_Mat3d_rotation(datamunge_cad_Vec3d axis, double angle);

/** @brief Applies the matrix to a column vector. */
DATAMUNGE_C_API datamunge_cad_Vec3d
datamunge_cad_Mat3d_multiply_vector(datamunge_cad_Mat3d a, datamunge_cad_Vec3d v);

/** @brief Multiplies two 3 by 3 matrices. */
DATAMUNGE_C_API datamunge_cad_Mat3d
datamunge_cad_Mat3d_multiply(datamunge_cad_Mat3d a, datamunge_cad_Mat3d b);

/** @brief Adds two 3 by 3 matrices. */
DATAMUNGE_C_API datamunge_cad_Mat3d
datamunge_cad_Mat3d_add(datamunge_cad_Mat3d a, datamunge_cad_Mat3d b);

/** @brief Scales every matrix element by the given factor. */
DATAMUNGE_C_API datamunge_cad_Mat3d datamunge_cad_Mat3d_scale(datamunge_cad_Mat3d a, double scale);

/** @brief Returns the determinant of a 3 by 3 matrix. */
DATAMUNGE_C_API double datamunge_cad_Mat3d_determinant(datamunge_cad_Mat3d a);

/** @brief Returns the transpose of a 3 by 3 matrix. */
DATAMUNGE_C_API datamunge_cad_Mat3d datamunge_cad_Mat3d_transpose(datamunge_cad_Mat3d a);

/** @brief Inverts a 3 by 3 matrix. Returns zero and leaves the output untouched if singular. */
DATAMUNGE_C_API int
datamunge_cad_Mat3d_inverse(datamunge_cad_Mat3d a, datamunge_cad_Mat3d* out, double tolerance);

/** @brief Solves a*x=b. Returns zero and leaves the output untouched if singular. */
DATAMUNGE_C_API int datamunge_cad_Mat3d_solve(
    datamunge_cad_Mat3d  a,
    datamunge_cad_Vec3d  b,
    datamunge_cad_Vec3d* out,
    double               tolerance);

/** @brief Returns an affine translation. */
DATAMUNGE_C_API datamunge_cad_Mat4d
datamunge_cad_Mat4d_translation(datamunge_cad_Vec3d translation);

/** @brief Returns an affine scaling. */
DATAMUNGE_C_API datamunge_cad_Mat4d datamunge_cad_Mat4d_scaling(datamunge_cad_Vec3d scale);

/** @brief Returns an affine right-handed axis-angle rotation. */
DATAMUNGE_C_API datamunge_cad_Mat4d
datamunge_cad_Mat4d_rotation(datamunge_cad_Vec3d axis, double angle);

/** @brief Builds a local-to-world frame, preserving the z-axis direction. */
DATAMUNGE_C_API datamunge_cad_Mat4d datamunge_cad_Mat4d_frame(
    datamunge_cad_Vec3d origin,
    datamunge_cad_Vec3d z_axis,
    datamunge_cad_Vec3d x_axis);

/** @brief Returns the 3 by 3 linear part. */
DATAMUNGE_C_API datamunge_cad_Mat3d datamunge_cad_Mat4d_linear_part(datamunge_cad_Mat4d a);

/** @brief Multiplies two 4 by 4 matrices. */
DATAMUNGE_C_API datamunge_cad_Mat4d
datamunge_cad_Mat4d_multiply(datamunge_cad_Mat4d a, datamunge_cad_Mat4d b);

/** @brief Applies an affine transform to a point. */
DATAMUNGE_C_API datamunge_cad_Vec3d
datamunge_cad_Mat4d_transform_point(datamunge_cad_Mat4d a, datamunge_cad_Vec3d p);

/** @brief Applies only the linear part to a vector. */
DATAMUNGE_C_API datamunge_cad_Vec3d
datamunge_cad_Mat4d_transform_vector(datamunge_cad_Mat4d a, datamunge_cad_Vec3d v);

/** @brief Applies the inverse transpose to a normal, with a linear fallback when singular. */
DATAMUNGE_C_API datamunge_cad_Vec3d
datamunge_cad_Mat4d_transform_normal(datamunge_cad_Mat4d a, datamunge_cad_Vec3d n);

/** @brief Returns the determinant of the linear part. */
DATAMUNGE_C_API double datamunge_cad_Mat4d_linear_determinant(datamunge_cad_Mat4d a);

/** @brief Inverts a general 4 by 4 matrix. Returns zero and leaves the output untouched if
 * singular. */
DATAMUNGE_C_API int
datamunge_cad_Mat4d_inverse(datamunge_cad_Mat4d a, datamunge_cad_Mat4d* out, double tolerance);

/** @brief Termination reason for a numerical solve. */
typedef enum datamunge_cad_SolveStatus {
  DATAMUNGE_CAD_SOLVE_CONVERGED,      /**< Convergence criteria were met. */
  DATAMUNGE_CAD_SOLVE_MAX_ITERATIONS, /**< The iteration budget was exhausted. */
  DATAMUNGE_CAD_SOLVE_DIVERGED,       /**< The endpoints did not bracket a root. */
  DATAMUNGE_CAD_SOLVE_SINGULAR        /**< The system was singular. */
} datamunge_cad_SolveStatus;

/** @brief Numerical result, distinct from errors returned by the C API or callback. */
typedef struct datamunge_cad_SolveResult {
  datamunge_cad_SolveStatus status;     /**< Numerical termination reason. */
  int                       iterations; /**< Number of iterations. */
  double                    residual;   /**< Final residual, or function value for minimization. */
} datamunge_cad_SolveResult;

/** @brief Iteration limit and tolerances for the residual and step. */
typedef struct datamunge_cad_SolveOptions {
  int    max_iterations; /**< Iteration budget. */
  double f_tol;          /**< Residual tolerance. */
  double x_tol;          /**< Step tolerance. */
} datamunge_cad_SolveOptions;

/** @brief Returns the default scalar solver options. */
DATAMUNGE_C_INLINE datamunge_cad_SolveOptions datamunge_cad_solve_options(void) {
  const datamunge_cad_SolveOptions options = {100, 1e-12, 1e-12};
  return options;
}

/** @brief Evaluates a scalar callback. Any returned error stops the algorithm. */
typedef datamunge_status (*datamunge_cad_ScalarFn)(double x, void* context, double* value);

/** @brief Evaluates a scalar callback and its first derivative. */
typedef datamunge_status (
    *datamunge_cad_ScalarDerivativeFn)(double x, void* context, double* value, double* derivative);

/** @brief Finds a bracketed root by safeguarded Newton steps and bisection.
 *  @param f Callback that evaluates the function and derivative.
 *  @param context Opaque callback state.
 *  @param a First bracket endpoint.
 *  @param b Second bracket endpoint.
 *  @param root Receives the best root estimate unless the endpoints do not bracket a root.
 *  @param options Solver stopping tolerances and iteration budget.
 *  @param result Receives the numerical outcome.
 *  @return DATAMUNGE_OK, an argument error, or the first callback error.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_newton_bracketed(
    datamunge_cad_ScalarDerivativeFn f,
    void*                            context,
    double                           a,
    double                           b,
    double*                          root,
    datamunge_cad_SolveOptions       options,
    datamunge_cad_SolveResult*       result);

/** @brief Finds a bracketed root using Brent's method. Outputs follow
 * datamunge_cad_newton_bracketed(). */
DATAMUNGE_C_API datamunge_status datamunge_cad_brent_root(
    datamunge_cad_ScalarFn     f,
    void*                      context,
    double                     a,
    double                     b,
    double*                    root,
    datamunge_cad_SolveOptions options,
    datamunge_cad_SolveResult* result);

/** @brief Minimizes a scalar function on an interval using Brent's method. */
DATAMUNGE_C_API datamunge_status datamunge_cad_brent_minimize(
    datamunge_cad_ScalarFn     f,
    void*                      context,
    double                     a,
    double                     b,
    double*                    arg_min,
    double*                    min_value,
    datamunge_cad_SolveOptions options,
    datamunge_cad_SolveResult* result);

/** @brief Fills caller storage with the n-point Gauss-Legendre nodes and weights on [-1,1].
 *  @param n Rule order. A nonpositive order leaves the caller storage alone.
 *  @param nodes Receives n node coordinates.
 *  @param weights Receives n weights.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT for missing output arrays.
 */
DATAMUNGE_C_API datamunge_status
datamunge_cad_gauss_legendre_rule(int n, double* nodes, double* weights);

/** @brief Integrates a scalar function over [a,b] with an n-point Gauss-Legendre rule. */
DATAMUNGE_C_API datamunge_status datamunge_cad_gauss_legendre(
    datamunge_cad_ScalarFn f,
    void*                  context,
    double                 a,
    double                 b,
    int                    n,
    double*                value);

/** @brief Integrates a scalar function with adaptive Gauss-Kronrod quadrature.
 *  @param f Callback that evaluates the integrand.
 *  @param context Opaque callback state.
 *  @param a Start of the interval.
 *  @param b End of the interval.
 *  @param abs_tol Requested absolute error tolerance.
 *  @param max_depth Maximum subdivision depth.
 *  @param value Receives the integral.
 *  @param out_error Optionally receives the summed error estimate.
 *  @return DATAMUNGE_OK, an argument error, or the first callback error.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_adaptive_quadrature(
    datamunge_cad_ScalarFn f,
    void*                  context,
    double                 a,
    double                 b,
    double                 abs_tol,
    int                    max_depth,
    double*                value,
    double*                out_error);

/** @brief Writes zero off the diagonal and one on it, including for rectangular matrices.
 *  @param out Writable matrix view.
 *  @par Example
 *  @code
 *  double data[4];
 *  datamunge_cad_matrix_identity(datamunge_mat_f64_of(data, 2, 2));
 *  @endcode */
DATAMUNGE_C_API void datamunge_cad_matrix_identity(datamunge_mat_f64 out);

/** @brief Transposes a strided matrix into caller storage.
 *  @param a Input matrix.
 *  @param out Writable view with the opposite shape and disjoint storage.
 *  @par Example
 *  @code
 *  double input[] = {1., 2.}, output[2];
 *  datamunge_cad_matrix_transpose(datamunge_cmat_f64_of(input, 1, 2), datamunge_mat_f64_of(output,
 * 2, 1));
 *  @endcode */
DATAMUNGE_C_API void datamunge_cad_matrix_transpose(datamunge_cmat_f64 a, datamunge_mat_f64 out);

/** @brief Multiplies strided matrices, or writes zeros if their inner extents differ.
 *  @param a Left matrix.
 *  @param b Right matrix.
 *  @param out Writable a.rows by b.cols view with disjoint storage.
 *  @par Example
 *  @code
 *  double a[] = {1., 2.}, b[] = {3., 4.}, result;
 *  datamunge_cad_matrix_multiply(datamunge_cmat_f64_of(a, 1, 2), datamunge_cmat_f64_of(b, 2, 1),
 *                                datamunge_mat_f64_of(&result, 1, 1));
 *  @endcode */
DATAMUNGE_C_API void
datamunge_cad_matrix_multiply(datamunge_cmat_f64 a, datamunge_cmat_f64 b, datamunge_mat_f64 out);

/** @brief Multiplies a matrix by a vector, or writes zeros if their inner extents differ.
 *  @param a Input matrix.
 *  @param b Input vector.
 *  @param out Writable view of a.rows elements with disjoint storage.
 *  @par Example
 *  @code
 *  double a[] = {1., 2.}, b[] = {3., 4.}, result;
 *  datamunge_cad_matrix_multiply_vector(datamunge_cmat_f64_of(a, 1, 2), datamunge_cvec_f64_of(b,
 * 2), datamunge_vec_f64_of(&result, 1));
 *  @endcode */
DATAMUNGE_C_API void datamunge_cad_matrix_multiply_vector(
    datamunge_cmat_f64 a,
    datamunge_cvec_f64 b,
    datamunge_vec_f64  out);

/** @brief Solves a square system with partial-pivoted LU.
 *  @param a Read-only coefficient matrix.
 *  @param b Right-hand side view of a.rows elements.
 *  @param out Solution view of a.cols elements, written only when solved. May overlap b.
 *  @param tolerance Absolute pivot threshold.
 *  @param solved Receives one on success or zero on incompatible shape or unusable pivots.
 *  @return DATAMUNGE_OK on a numerical result, DATAMUNGE_INVALID_ARGUMENT for missing storage,
 *  DATAMUNGE_LENGTH_ERROR for unrepresentable workspace, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  double a = 2., b = 4., solution;
 *  int solved;
 *  datamunge_cad_matrix_solve_lu(datamunge_cmat_f64_of(&a, 1, 1), datamunge_cvec_f64_of(&b, 1),
 *                                  datamunge_vec_f64_of(&solution, 1), 1e-14, &solved);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_cad_matrix_solve_lu(
    datamunge_cmat_f64 a,
    datamunge_cvec_f64 b,
    datamunge_vec_f64  out,
    double             tolerance,
    int*               solved);

/** @brief Solves a square positive-definite system using the lower triangle.
 *  @param a Read-only coefficient matrix.
 *  @param b Right-hand side view of a.rows elements.
 *  @param out Solution view of a.cols elements, written only when solved. May overlap b.
 *  @param tolerance Absolute pivot threshold.
 *  @param solved Receives one on success or zero on incompatible shape or unusable pivots.
 *  @return DATAMUNGE_OK on a numerical result, DATAMUNGE_INVALID_ARGUMENT for missing storage,
 *  DATAMUNGE_LENGTH_ERROR for unrepresentable workspace, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  double a = 2., b = 4., solution;
 *  int solved;
 *  datamunge_cad_matrix_solve_cholesky(datamunge_cmat_f64_of(&a, 1, 1), datamunge_cvec_f64_of(&b,
 * 1), datamunge_vec_f64_of(&solution, 1), 1e-14, &solved);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_cad_matrix_solve_cholesky(
    datamunge_cmat_f64 a,
    datamunge_cvec_f64 b,
    datamunge_vec_f64  out,
    double             tolerance,
    int*               solved);

/** @brief Solves a nonempty, full-column-rank least-squares system using Householder QR.
 *  @param a Read-only coefficient matrix.
 *  @param b Right-hand side view of a.rows elements.
 *  @param out Solution view of a.cols elements, written only when solved. May overlap b.
 *  @param tolerance Absolute pivot threshold.
 *  @param solved Receives one on success or zero on incompatible shape or unusable pivots.
 *  @return DATAMUNGE_OK on a numerical result, DATAMUNGE_INVALID_ARGUMENT for missing storage,
 *  DATAMUNGE_LENGTH_ERROR for unrepresentable workspace, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  double a = 2., b = 4., solution;
 *  int solved;
 *  datamunge_cad_matrix_solve_least_squares(datamunge_cmat_f64_of(&a, 1, 1),
 * datamunge_cvec_f64_of(&b, 1), datamunge_vec_f64_of(&solution, 1), 1e-14, &solved);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_cad_matrix_solve_least_squares(
    datamunge_cmat_f64 a,
    datamunge_cvec_f64 b,
    datamunge_vec_f64  out,
    double             tolerance,
    int*               solved);

/** @brief Computes the thin one-sided Jacobi decomposition A = U diag(s) V^T.
 *  @param a Nonempty matrix, with k = min(a.rows, a.cols).
 *  @param u Optional writable a.rows by k left factor. Zero singular values
 *  leave the corresponding column of the decomposed tall matrix's left factor at zero.
 *  @param s Writable vector of k singular values in descending order. Ties
 *  keep rotated column order, and NaNs are sorted last.
 *  @param v Optional writable a.cols by k right factor. Outputs must be disjoint.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid views,
 *  DATAMUNGE_LENGTH_ERROR for workspace size overflow, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  double a[] = {3., 0., 0., 2.}, s[2];
 *  datamunge_cad_matrix_svd(datamunge_cmat_f64_of(a, 2, 2), NULL, datamunge_vec_f64_of(s, 2),
 * NULL);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_cad_matrix_svd(
    datamunge_cmat_f64 a,
    datamunge_mat_f64* u,
    datamunge_vec_f64  s,
    datamunge_mat_f64* v);

/** @brief Counts singular values greater than a relative threshold.
 *  @param a Nonempty matrix.
 *  @param relative_tolerance Multiplier of the largest singular value.
 *  @param rank Receives the numerical rank on success.
 *  @return Status codes as in datamunge_cad_matrix_svd().
 *  @par Example
 *  @code
 *  double a[] = {1., 1., 1., 1.};
 *  size_t rank;
 *  datamunge_cad_matrix_rank(datamunge_cmat_f64_of(a, 2, 2), 1e-10, &rank);
 *  @endcode */
DATAMUNGE_C_API datamunge_status
datamunge_cad_matrix_rank(datamunge_cmat_f64 a, double relative_tolerance, size_t* rank);

/** @brief Computes an orthonormal basis for the numerical right null space.
 *  @param a Nonempty matrix.
 *  @param relative_tolerance Multiplier of the largest singular value.
 *  @param basis Receives @p count rows of a.cols elements, or NULL for an
 *  empty basis. Release with datamunge_free().
 *  @param count Receives the number of basis vectors on success.
 *  @return Status codes as in datamunge_cad_matrix_svd().
 *  @par Example
 *  @code
 *  double a[] = {1., 1.}, *basis = NULL;
 *  size_t count;
 *  datamunge_cad_matrix_nullspace(datamunge_cmat_f64_of(a, 1, 2), 1e-10, &basis, &count);
 *  datamunge_free(basis);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_cad_matrix_nullspace(
    datamunge_cmat_f64 a,
    double             relative_tolerance,
    double**           basis,
    size_t*            count);

/** @brief Evaluates residuals and their Jacobian at the given parameters.
 *  @param x Read-only parameter vector.
 *  @param context User state passed to the solver.
 *  @param residual Writable residual vector. The Newton solver preserves its previous
 *  contents between evaluations. Levenberg–Marquardt starts each evaluation with zeros.
 *  @param jacobian Zero-initialized writable matrix with residuals as rows and parameters as
 * columns.
 *  @return DATAMUNGE_OK, or a failure status to stop at the last accepted parameters.
 */
typedef datamunge_status (*datamunge_cad_SystemFn)(
    datamunge_cvec_f64 x,
    void*              context,
    datamunge_vec_f64  residual,
    datamunge_mat_f64  jacobian);

/** @brief Solves a square nonlinear system using Newton steps with partial-pivoted LU.
 *  @param evaluate Evaluates n residuals and an n by n Jacobian.
 *  @param context User state.
 *  @param x Writable vector of n parameters, updated after each successful step.
 *  @param options Iteration and convergence limits.
 *  @param result Receives the numerical stopping reason and residual on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid views,
 *  DATAMUNGE_LENGTH_ERROR for oversized workspace, DATAMUNGE_NO_MEMORY, or the callback status.
 *  @par Example
 *  @code
 *  #include <datamunge/cad/math.h>
 *  static datamunge_status eval(
 *      datamunge_cvec_f64 x, void* context, datamunge_vec_f64 r, datamunge_mat_f64 j) {
 *    (void)context;
 *    double value = datamunge_cvec_f64_get(x, 0);
 *    *datamunge_vec_f64_at(r, 0) = value * value - 2.0;
 *    *datamunge_mat_f64_at(j, 0, 0) = 2.0 * value;
 *    return DATAMUNGE_OK;
 *  }
 *  int main(void) {
 *    double x = 2.0;
 *    datamunge_cad_SolveResult result;
 *    datamunge_cad_SolveOptions options = datamunge_cad_solve_options();
 *    if (datamunge_cad_newton_solve(eval, NULL, datamunge_vec_f64_of(&x, 1),
 *                                  options, &result) != DATAMUNGE_OK ||
 *        result.status != DATAMUNGE_CAD_SOLVE_CONVERGED) return 1;
 *    x = 2.0;
 *    if (datamunge_cad_levenberg_marquardt(eval, NULL, datamunge_vec_f64_of(&x, 1), 1,
 *                                         options, 1e-3, &result) != DATAMUNGE_OK) return 1;
 *    return result.status != DATAMUNGE_CAD_SOLVE_CONVERGED;
 *  }
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_cad_newton_solve(
    datamunge_cad_SystemFn     evaluate,
    void*                      context,
    datamunge_vec_f64          x,
    datamunge_cad_SolveOptions options,
    datamunge_cad_SolveResult* result);

/** @brief Minimizes the sum of squared residuals using diagonally damped normal equations.
 *  @param evaluate Evaluates m residuals and an m by n Jacobian.
 *  @param context User state.
 *  @param x Writable vector of n parameters, updated only after accepting a lower-cost step.
 *  @param residual_count Number m of residuals, which can be greater or smaller than n.
 *  @param options Iteration and convergence limits.
 *  @param lambda0 Initial damping multiplier.
 *  @param result Receives the numerical stopping reason and residual on success.
 *  @return Status codes as in datamunge_cad_newton_solve().
 *  @see datamunge_cad_newton_solve() for an example using both solvers. */
DATAMUNGE_C_API datamunge_status datamunge_cad_levenberg_marquardt(
    datamunge_cad_SystemFn     evaluate,
    void*                      context,
    datamunge_vec_f64          x,
    size_t                     residual_count,
    datamunge_cad_SolveOptions options,
    double                     lambda0,
    datamunge_cad_SolveResult* result);

DATAMUNGE_C_END
#endif
