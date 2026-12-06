/** @file nurbs_impl.h
 *  @brief Private arithmetic shared by the NURBS C kernels and their adapters.
 */
#ifndef DATAMUNGE_CAD_NURBS_IMPL_H
#define DATAMUNGE_CAD_NURBS_IMPL_H

#include <datamunge/cad/nurbs.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief Optional C-compatible stack storage for a temporary edit. */
typedef struct datamunge_cad_NurbsScratch {
  double* knots;            /**< Zero-initialized knot storage. */
  size_t  knot_capacity;    /**< Available knot slots. */
  void*   control;          /**< Zero-initialized homogeneous point bytes. */
  size_t  control_capacity; /**< Available control slots. */
} datamunge_cad_NurbsScratch;

DATAMUNGE_C_BEGIN

/** @brief Inserts knots, borrowing the supplied scratch when both arrays fit. */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_insert_scratch(
    int                               degree,
    datamunge_cvec_f64                knots,
    datamunge_cad_NurbsControl        control,
    double                            u,
    int                               multiplicity,
    const datamunge_cad_NurbsScratch* scratch,
    datamunge_cad_NurbsEdit*          out);

/** @brief Refines knots, borrowing the supplied scratch when both arrays fit. */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_refine_scratch(
    int                               degree,
    datamunge_cvec_f64                knots,
    datamunge_cad_NurbsControl        control,
    datamunge_cvec_f64                additions,
    const datamunge_cad_NurbsScratch* scratch,
    datamunge_cad_NurbsEdit*          out);

/** @brief Elevates a degree, borrowing the supplied scratch when both arrays fit. */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_elevate_scratch(
    int                               degree,
    datamunge_cvec_f64                knots,
    datamunge_cad_NurbsControl        control,
    int                               times,
    const datamunge_cad_NurbsScratch* scratch,
    datamunge_cad_NurbsEdit*          out);

DATAMUNGE_C_END

/** @brief Exact binomial coefficients through order 40, as used by the rational derivatives. */
static inline double nurbs_binomial(int n, int k) {
  if (k < 0 || k > n || n > 40)
    return 0.0;
  if (k > n - k)
    k = n - k;
  if (k == 0)
    return 1.0;
  if (k == 1)
    return (double)n;
  uint64_t value = 1;
  for (int i = 1; i <= k; ++i)
    value = value * (uint64_t)(n - k + i) / (uint64_t)i;
  return (double)value;
}

/** @brief Finds a span with endpoint clamping and bounds checks. */
static inline int find_span(int degree, datamunge_cvec_f64 knots, double u, int control_count) {
  if (degree < 0 || control_count <= degree || !knots.data ||
      knots.size < (size_t)control_count + (size_t)degree + 1)
    return -1;
  const int n = control_count - 1;
  if (u >= datamunge_cvec_f64_get(knots, (size_t)control_count))
    return n;
  if (u <= datamunge_cvec_f64_get(knots, (size_t)degree))
    return degree;
  int low = degree, high = control_count;
  while (high > low) {
    const int    mid   = low + (high - low) / 2;
    const double lower = datamunge_cvec_f64_get(knots, (size_t)mid);
    const double upper = datamunge_cvec_f64_get(knots, (size_t)mid + 1);
    if (u < lower)
      high = mid;
    else if (u >= upper) {
      if (mid == low && high - low == 1)
        return -1;
      low = mid;
    } else
      return mid;
  }
  return -1;
}

/** @brief Evaluates the local basis with caller-provided scratch. */
static inline void basis_values(
    int                span,
    double             u,
    int                degree,
    datamunge_cvec_f64 knots,
    double*            out,
    double*            left,
    double*            right) {
  out[0] = 1.0;
  for (int j = 1; j <= degree; ++j) {
    left[j]      = u - datamunge_cvec_f64_get(knots, (size_t)span + 1 - (size_t)j);
    right[j]     = datamunge_cvec_f64_get(knots, (size_t)span + (size_t)j) - u;
    double saved = 0.0;
    for (int r = 0; r < j; ++r) {
      const double denominator = right[r + 1] + left[j - r];
      const double temp        = out[r] / denominator;
      out[r]                   = saved + right[r + 1] * temp;
      saved                    = left[j - r] * temp;
    }
    out[j] = saved;
  }
}

/** @brief Bounds the storage needed to elevate a clamped curve, or returns zero on overflow. */
static inline size_t elevation_capacity(size_t control_count, int degree, int times) {
  if (degree < 1 || degree > 40 || times <= 0 || times > 40 - degree)
    return 0;
  const size_t tail = 3 * ((size_t)(degree + times) + 1) + 8;
  if (control_count > (INT_MAX - tail) / ((size_t)times + 1))
    return 0;
  return control_count * ((size_t)times + 1) + tail;
}

/** @brief Reads one packed homogeneous vector without aliasing the original array type. */
static inline datamunge_cad_Vec4d control_at(datamunge_cad_NurbsControl control, size_t i) {
  datamunge_cad_Vec4d value;
  memcpy(&value, (const unsigned char*)control.data + i * sizeof(value), sizeof(value));
  return value;
}

/** @brief Adds one scaled control point to a homogeneous accumulator. */
static inline datamunge_cad_Vec4d
add_scaled(datamunge_cad_Vec4d sum, datamunge_cad_NurbsControl control, size_t i, double scale) {
  return datamunge_cad_Vec4d_add(sum, datamunge_cad_Vec4d_scale(control_at(control, i), scale));
}

/** @brief Evaluates one span using packed workspace for its basis and two sides. */
static inline datamunge_cad_Vec4d curve_span_point(
    int                        degree,
    int                        span,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    double                     u,
    double*                    basis) {
  const size_t width = (size_t)degree + 1;
  basis_values(span, u, degree, knots, basis, basis + width, basis + 2 * width);
  const size_t        first = (size_t)(span - degree);
  datamunge_cad_Vec4d sum   = {0, 0, 0, 0};
  for (size_t i = 0; i < width; ++i)
    sum = add_scaled(sum, control, first + i, basis[i]);
  return sum;
}

/** @brief Evaluates common curve degrees using only local workspace. */
static inline int curve_point_stack(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    double                     u,
    datamunge_cad_Vec4d*       point) {
  if (degree > 15 || control.count > INT_MAX || control.count > SIZE_MAX / sizeof(*point) ||
      (control.count && !control.data))
    return 0;
  const int span = find_span(degree, knots, u, (int)control.count);
  if (span < 0) {
    const datamunge_cad_Vec4d zero = {0, 0, 0, 0};
    *point                         = zero;
  } else {
    double local[48];
    if (degree == 2)
      *point = curve_span_point(2, span, knots, control, u, local);
    else if (degree == 3)
      *point = curve_span_point(3, span, knots, control, u, local);
    else
      *point = curve_span_point(degree, span, knots, control, u, local);
  }
  return 1;
}

/** @brief Tests knot/control dimensions needed by the indexed edit algorithms. */
static inline int
edit_shape(int degree, datamunge_cvec_f64 knots, datamunge_cad_NurbsControl control) {
  return degree >= 1 && control.count > (size_t)degree && knots.data && control.data &&
         knots.size < INT_MAX && control.count <= SIZE_MAX / sizeof(datamunge_cad_Vec4d) &&
         knots.size == control.count + (size_t)degree + 1;
}

/** @brief Interpolates homogeneous points in the specified order. */
static inline datamunge_cad_Vec4d
blend_controls(datamunge_cad_Vec4d first, datamunge_cad_Vec4d second, double alpha) {
  return datamunge_cad_Vec4d_add(
      datamunge_cad_Vec4d_scale(first, alpha), datamunge_cad_Vec4d_scale(second, 1.0 - alpha));
}

/** @brief Copies a logical knot range from a strided view. */
static inline void copy_knots(double* out, datamunge_cvec_f64 knots, size_t first, size_t count) {
  if (knots.stride == 1) {
    memcpy(out, knots.data + first, count * sizeof(*out));
  } else {
    for (size_t i = 0; i < count; ++i)
      out[i] = datamunge_cvec_f64_get(knots, first + i);
  }
}

/** @brief Writes a homogeneous control without accessing its caller's object type. */
static inline void put_control(void* points, size_t index, datamunge_cad_Vec4d value) {
  memcpy((unsigned char*)points + index * sizeof(value), &value, sizeof(value));
}

/** @brief Reads a previously written homogeneous control. */
static inline datamunge_cad_Vec4d get_control(const void* points, size_t index) {
  const datamunge_cad_NurbsControl view = {points, 0};
  return control_at(view, index);
}

/** @brief Orders finite knot values for refinement. */
static inline int compare_knots(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

/** @brief Finds the rightmost interior span of a sorted knot vector. */
static inline int refinement_span(int degree, int count, datamunge_cvec_f64 knots, double u) {
  if (u <= datamunge_cvec_f64_get(knots, (size_t)degree))
    return degree;
  if (u >= datamunge_cvec_f64_get(knots, (size_t)count))
    return count - 1;
  int low = degree, high = count;
  while (high - low > 1) {
    const int middle = low + (high - low) / 2;
    if (u < datamunge_cvec_f64_get(knots, (size_t)middle))
      high = middle;
    else
      low = middle;
  }
  return low;
}

/** @brief Sorts additions and locates the first and final spans they affect. */
static inline int prepare_refinement(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    datamunge_cvec_f64         additions,
    double*                    sorted,
    int*                       first_span,
    int*                       after_last_span) {
  const double lo = datamunge_cvec_f64_get(knots, (size_t)degree);
  const double hi = datamunge_cvec_f64_get(knots, control.count);
  if (additions.size <= 16) {
    for (size_t i = 0; i < additions.size; ++i) {
      const double value = datamunge_cvec_f64_get(additions, i);
      if (!(value >= lo && value <= hi))
        return 0;
      size_t j = i;
      while (j && sorted[j - 1] > value) {
        sorted[j] = sorted[j - 1];
        --j;
      }
      sorted[j] = value;
    }
  } else {
    for (size_t i = 0; i < additions.size; ++i) {
      const double value = datamunge_cvec_f64_get(additions, i);
      if (!(value >= lo && value <= hi))
        return 0;
      sorted[i] = value;
    }
    qsort(sorted, additions.size, sizeof(*sorted), compare_knots);
  }
  *first_span = refinement_span(degree, (int)control.count, knots, sorted[0]);
  *after_last_span =
      refinement_span(degree, (int)control.count, knots, sorted[additions.size - 1]) + 1;
  return *after_last_span > *first_span;
}

/** @brief Applies A5.4 into initialized disjoint output arrays. */
static inline void refine_controls(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    const double*              sorted,
    size_t                     count,
    int                        a,
    int                        b,
    double*                    ubar,
    void*                      qw) {
  const int    r      = (int)count - 1;
  const size_t scalar = sizeof(datamunge_cad_Vec4d);
  const size_t first  = (size_t)b - 1;
  const size_t tail   = (size_t)b + (size_t)degree;
  memcpy(qw, control.data, ((size_t)(a - degree) + 1) * scalar);
  memcpy(
      (unsigned char*)qw + (first + count) * scalar,
      (const unsigned char*)control.data + first * scalar,
      (control.count - first) * scalar);
  copy_knots(ubar, knots, 0, (size_t)a + 1);
  copy_knots(ubar + tail + count, knots, tail, knots.size - tail);

  int i = b + degree - 1;
  int k = b + degree + r;
  for (int j = r; j >= 0; --j) {
    while (i > a && sorted[j] <= datamunge_cvec_f64_get(knots, (size_t)i)) {
      put_control(qw, (size_t)(k - degree - 1), control_at(control, (size_t)(i - degree - 1)));
      ubar[k] = datamunge_cvec_f64_get(knots, (size_t)(i));
      --k;
      --i;
    }
    datamunge_cad_Vec4d previous = get_control(qw, (size_t)(k - degree));
    put_control(qw, (size_t)(k - degree - 1), previous);
    for (int l = 1; l <= degree; ++l) {
      const int                 index = k - degree + l;
      const datamunge_cad_Vec4d next  = get_control(qw, (size_t)index);
      double                    alpha = ubar[k + l] - sorted[j];
      if (alpha == 0.0) {
        put_control(qw, (size_t)(index - 1), next);
      } else {
        alpha /= (ubar[k + l] - datamunge_cvec_f64_get(knots, (size_t)(i - degree + l)));
        put_control(qw, (size_t)(index - 1), blend_controls(previous, next, alpha));
      }
      previous = next;
    }
    ubar[k] = sorted[j];
    --k;
  }
}

#endif
