// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/** @file nurbs.c
 *  @brief Native spline evaluation, shape-preserving edits, and fitting.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/cad/nurbs.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#include "nurbs_impl.h"

/** @brief Reuses stack scratch for small spline degrees and checks larger allocations. */
static datamunge_status
scratch_doubles(size_t rows, size_t cols, double* local, size_t capacity, double** out) {
  if (cols && rows > SIZE_MAX / sizeof(double) / cols)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NURBS workspace is too large");
  size_t count = rows * cols;
  *out         = count <= capacity ? local : datamunge_alloc(count * sizeof(double));
  return *out ? DATAMUNGE_OK
              : datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate NURBS workspace");
}

datamunge_status
datamunge_cad_nurbs_validate_knots(datamunge_cvec_f64 knots, int degree, int control_count) {
  if (degree < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "degree must be at least 1");
  if (control_count <= degree)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "a degree-%d curve needs at least %zu control points, got %d",
        degree,
        (size_t)degree + 1,
        control_count);
  const size_t expected = (size_t)control_count + (size_t)degree + 1;
  if (knots.size != expected)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "knot vector must have control_point_count + degree + 1 = %zu entries, got %zu",
        expected,
        knots.size);
  if (!knots.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing knot entries");
  for (size_t i = 0; i < knots.size; ++i) {
    const double value = datamunge_cvec_f64_get(knots, i);
    if (isnan(value))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knot vector has NaN at index %zu", i);
    if (i && value < datamunge_cvec_f64_get(knots, i - 1))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "knot vector is not non-decreasing at index %zu", i);
  }
  if (!(datamunge_cvec_f64_get(knots, knots.size - 1) > datamunge_cvec_f64_get(knots, 0)))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "knot vector spans an empty parameter range");
  for (size_t i = 0; i < knots.size;) {
    const double value = datamunge_cvec_f64_get(knots, i);
    size_t       j     = i + 1;
    while (j < knots.size && datamunge_cvec_f64_get(knots, j) == value)
      ++j;
    const int    at_end = i == 0 || j == knots.size;
    const size_t limit  = (size_t)degree + (size_t)at_end;
    if (j - i > limit)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT,
          "knot %f has multiplicity %zu, above the limit of %zu for %s",
          value,
          j - i,
          limit,
          at_end ? "an end knot" : "an interior knot");
    i = j;
  }
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_cad_nurbs_clamped_uniform_knots(int degree, int control_count, datamunge_vec_f64 knots) {
  if (degree < 1 || control_count <= degree || !knots.data ||
      knots.size != (size_t)control_count + (size_t)degree + 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid clamped uniform knot dimensions");
  const int interior = control_count - degree - 1;
  for (int i = 0; i <= degree; ++i) {
    *datamunge_vec_f64_at(knots, (size_t)i)                  = 0.0;
    *datamunge_vec_f64_at(knots, knots.size - 1 - (size_t)i) = 1.0;
  }
  for (int i = 1; i <= interior; ++i)
    *datamunge_vec_f64_at(knots, (size_t)degree + (size_t)i) = (double)i / (double)(interior + 1);
  return DATAMUNGE_OK;
}

int datamunge_cad_nurbs_is_clamped(datamunge_cvec_f64 knots, int degree) {
  if (degree < 0 || !knots.data || knots.size / 2 < (size_t)degree + 1)
    return 0;
  for (size_t i = 1; i <= (size_t)degree; ++i) {
    if (datamunge_cvec_f64_get(knots, i) != datamunge_cvec_f64_get(knots, 0))
      return 0;
    if (datamunge_cvec_f64_get(knots, knots.size - 1 - i) !=
        datamunge_cvec_f64_get(knots, knots.size - 1))
      return 0;
  }
  return 1;
}

datamunge_cad_Interval
datamunge_cad_nurbs_knot_domain(datamunge_cvec_f64 knots, int degree, int count) {
  datamunge_cad_Interval result = {0.0, 0.0};
  if (knots.size && knots.data && degree >= 0 && count >= 0) {
    const size_t lo = (size_t)degree < knots.size ? (size_t)degree : knots.size - 1;
    const size_t hi = (size_t)count < knots.size ? (size_t)count : knots.size - 1;
    result.lo       = datamunge_cvec_f64_get(knots, lo);
    result.hi       = datamunge_cvec_f64_get(knots, hi);
  }
  return result;
}

size_t datamunge_cad_nurbs_interior_knots(
    datamunge_cvec_f64      knots,
    int                     degree,
    int                     control_count,
    datamunge_cad_KnotSpan* out,
    size_t                  capacity) {
  if (!knots.data)
    return 0;
  const datamunge_cad_Interval domain =
      datamunge_cad_nurbs_knot_domain(knots, degree, control_count);
  size_t count = 0;
  for (size_t i = 0; i < knots.size;) {
    const double value = datamunge_cvec_f64_get(knots, i);
    size_t       j     = i + 1;
    while (j < knots.size && datamunge_cvec_f64_get(knots, j) == value)
      ++j;
    if (value > domain.lo && value < domain.hi) {
      if (out && count < capacity)
        out[count] = (datamunge_cad_KnotSpan){value, (int)(j - i)};
      ++count;
    }
    i = j;
  }
  return count;
}

int datamunge_cad_nurbs_find_span(
    int                degree,
    datamunge_cvec_f64 knots,
    double             u,
    int                control_count) {
  return find_span(degree, knots, u, control_count);
}

/** @brief Checks the span's required window of knots before an evaluation. */
static int valid_span(int span, int degree, datamunge_cvec_f64 knots) {
  return degree >= 0 && degree < INT_MAX && span >= degree && knots.data &&
         (size_t)span + (size_t)degree < knots.size;
}

datamunge_status datamunge_cad_nurbs_basis_functions(
    int                span,
    double             u,
    int                degree,
    datamunge_cvec_f64 knots,
    double*            out) {
  if (!out || !valid_span(span, degree, knots))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS basis span or output");
  double       local[32], *scratch;
  const size_t width = (size_t)degree + 1;
  DATAMUNGE_TRY(scratch_doubles(2, width, local, sizeof(local) / sizeof(*local), &scratch));
  basis_values(span, u, degree, knots, out, scratch, scratch + width);
  if (scratch != local)
    datamunge_free(scratch);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_nurbs_basis_derivatives(
    int                span,
    double             u,
    int                degree,
    datamunge_cvec_f64 knots,
    datamunge_mat_f64  out) {
  if (!valid_span(span, degree, knots) || !out.rows || !out.data || out.cols != (size_t)degree + 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS derivative span or output");
  const size_t width          = out.cols;
  const int    max_derivative = out.rows - 1 < (size_t)degree ? (int)(out.rows - 1) : degree;
  double       local[128], *scratch;
  DATAMUNGE_TRY(scratch_doubles(width + 4, width, local, sizeof(local) / sizeof(*local), &scratch));
  double* ndu   = scratch;
  double* left  = ndu + width * width;
  double* right = left + width;
  double* a     = right + width;
  memset(ndu, 0, (width + 4) * width * sizeof(*ndu));
  for (size_t k = (size_t)max_derivative + 1; k < out.rows; ++k)
    for (size_t r = 0; r < width; ++r)
      *datamunge_mat_f64_at(out, k, r) = 0.0;
  ndu[(size_t)0 * width + (size_t)0] = 1.0;
  for (int j = 1; j <= degree; ++j) {
    left[j]      = u - datamunge_cvec_f64_get(knots, (size_t)(span + 1 - j));
    right[j]     = datamunge_cvec_f64_get(knots, (size_t)(span + j)) - u;
    double saved = 0.0;
    for (int r = 0; r < j; ++r) {
      // Lower triangle holds the knot differences, upper the basis
      // values -- one array doing two jobs, as the book has it.
      ndu[(size_t)j * width + (size_t)r] = right[r + 1] + left[j - r];
      const double temp =
          ndu[(size_t)r * width + (size_t)(j - 1)] / ndu[(size_t)j * width + (size_t)r];
      ndu[(size_t)r * width + (size_t)j] = saved + right[r + 1] * temp;
      saved                              = left[j - r] * temp;
    }
    ndu[(size_t)j * width + (size_t)j] = saved;
  }
  for (int j = 0; j <= degree; ++j)
    *datamunge_mat_f64_at(out, (size_t)0, (size_t)j) = ndu[(size_t)j * width + (size_t)degree];

  for (int r = 0; r <= degree; ++r) {
    int s1                           = 0;
    int s2                           = 1;
    a[(size_t)0 * width + (size_t)0] = 1.0;
    for (int k = 1; k <= max_derivative; ++k) {
      double    d  = 0.0;
      const int rk = r - k;
      const int pk = degree - k;
      if (r >= k) {
        a[(size_t)s2 * width + (size_t)0] =
            a[(size_t)s1 * width + (size_t)0] / ndu[(size_t)(pk + 1) * width + (size_t)rk];
        d = a[(size_t)s2 * width + (size_t)0] * ndu[(size_t)rk * width + (size_t)pk];
      }
      const int j1 = (rk >= -1) ? 1 : -rk;
      const int j2 = (r - 1 <= pk) ? (k - 1) : (degree - r);
      for (int j = j1; j <= j2; ++j) {
        a[(size_t)s2 * width + (size_t)j] =
            (a[(size_t)s1 * width + (size_t)j] - a[(size_t)s1 * width + (size_t)(j - 1)]) /
            ndu[(size_t)(pk + 1) * width + (size_t)(rk + j)];
        d += a[(size_t)s2 * width + (size_t)j] * ndu[(size_t)(rk + j) * width + (size_t)pk];
      }
      if (r <= pk) {
        a[(size_t)s2 * width + (size_t)k] =
            -a[(size_t)s1 * width + (size_t)(k - 1)] / ndu[(size_t)(pk + 1) * width + (size_t)r];
        d += a[(size_t)s2 * width + (size_t)k] * ndu[(size_t)r * width + (size_t)pk];
      }
      *datamunge_mat_f64_at(out, (size_t)k, (size_t)r) = d;
      const int previous                               = s1;
      s1                                               = s2;
      s2                                               = previous;
    }
  }
  // The factor p!/(p-k)!, accumulated rather than computed per term.
  double factor = (double)degree;
  for (int k = 1; k <= max_derivative; ++k) {
    for (int j = 0; j <= degree; ++j)
      *datamunge_mat_f64_at(out, (size_t)k, (size_t)j) *= factor;
    factor *= (degree - k);
  }
  if (scratch != local)
    datamunge_free(scratch);
  return DATAMUNGE_OK;
}

double datamunge_cad_nurbs_basis_direct(int i, int degree, datamunge_cvec_f64 knots, double u) {
  // The Cox-de Boor recurrence, evaluated literally. Exponential in
  // `degree` and written for clarity rather than speed -- it exists to
  // be an independent check on BasisFunctions above, so it deliberately
  // shares no code with it.
  if (i < 0 || degree < 0 || !knots.data || knots.size > INT_MAX ||
      (size_t)i + (size_t)degree + 1 >= knots.size)
    return 0.0;
  const int m = (int)knots.size - 1;
  if (degree == 0) {
    // The half-open convention, with the domain's right endpoint
    // included in the last non-empty span so the basis still sums to
    // one there.
    if (u >= datamunge_cvec_f64_get(knots, (size_t)i) &&
        u < datamunge_cvec_f64_get(knots, (size_t)(i + 1)))
      return 1.0;
    if (u == datamunge_cvec_f64_get(knots, (size_t)m) &&
        datamunge_cvec_f64_get(knots, (size_t)i) <= u &&
        u < datamunge_cvec_f64_get(knots, (size_t)m))
      return 1.0;
    // Right endpoint: belongs to the last span with non-zero width.
    if (u == datamunge_cvec_f64_get(knots, (size_t)m) &&
        datamunge_cvec_f64_get(knots, (size_t)i) < datamunge_cvec_f64_get(knots, (size_t)(i + 1)) &&
        datamunge_cvec_f64_get(knots, (size_t)(i + 1)) ==
            datamunge_cvec_f64_get(knots, (size_t)m)) {
      return 1.0;
    }
    return 0.0;
  }
  // 0/0 is defined to be 0 here, the standard convention that makes
  // repeated knots work.
  const double left_denominator = datamunge_cvec_f64_get(knots, (size_t)(i + degree)) -
                                  datamunge_cvec_f64_get(knots, (size_t)i);
  const double right_denominator = datamunge_cvec_f64_get(knots, (size_t)(i + degree + 1)) -
                                   datamunge_cvec_f64_get(knots, (size_t)(i + 1));
  double result = 0.0;
  if (left_denominator > 0.0) {
    result += (u - datamunge_cvec_f64_get(knots, (size_t)i)) / left_denominator *
              datamunge_cad_nurbs_basis_direct(i, degree - 1, knots, u);
  }
  if (right_denominator > 0.0) {
    result += (datamunge_cvec_f64_get(knots, (size_t)(i + degree + 1)) - u) / right_denominator *
              datamunge_cad_nurbs_basis_direct(i + 1, degree - 1, knots, u);
  }
  return result;
}

datamunge_status datamunge_cad_nurbs_curve_point(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    double                     u,
    datamunge_cad_Vec4d*       point) {
  if (!point || control.count > INT_MAX || control.count > SIZE_MAX / sizeof(datamunge_cad_Vec4d) ||
      (control.count && !control.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS curve point views");
  if (curve_point_stack(degree, knots, control, u, point))
    return DATAMUNGE_OK;
  const int           span = find_span(degree, knots, u, (int)control.count);
  datamunge_cad_Vec4d sum  = {0, 0, 0, 0};
  if (span >= 0) {
    double* basis;
    DATAMUNGE_TRY(scratch_doubles(3, (size_t)degree + 1, NULL, 0, &basis));
    sum = curve_span_point(degree, span, knots, control, u, basis);
    datamunge_free(basis);
  }
  *point = sum;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_nurbs_curve_derivatives(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    double                     u,
    void*                      out,
    size_t                     count) {
  if (!count)
    return DATAMUNGE_OK;
  if (!out || control.count > INT_MAX || control.count > SIZE_MAX / sizeof(datamunge_cad_Vec4d) ||
      (control.count && !control.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS curve derivative views");
  if (count > SIZE_MAX / sizeof(datamunge_cad_Vec4d))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NURBS derivative output is too large");
  const int span = find_span(degree, knots, u, (int)control.count);
  if (span < 0) {
    memset(out, 0, count * sizeof(datamunge_cad_Vec4d));
    return DATAMUNGE_OK;
  }
  const size_t width = (size_t)degree + 1;
  const size_t rows  = width < count ? width : count;
  double       local[64], *values;
  DATAMUNGE_TRY(scratch_doubles(rows, width, local, sizeof(local) / sizeof(*local), &values));
  const datamunge_status status = datamunge_cad_nurbs_basis_derivatives(
      span, u, degree, knots, datamunge_mat_f64_of(values, rows, width));
  if (status == DATAMUNGE_OK) {
    memset(out, 0, count * sizeof(datamunge_cad_Vec4d));
    const size_t first = (size_t)(span - degree);
    for (size_t k = 0; k < rows; ++k) {
      datamunge_cad_Vec4d sum = {0, 0, 0, 0};
      for (size_t j = 0; j < width; ++j)
        sum = add_scaled(sum, control, first + j, values[k * width + j]);
      memcpy((unsigned char*)out + k * sizeof(sum), &sum, sizeof(sum));
    }
  }
  if (values != local)
    datamunge_free(values);
  return status;
}

void datamunge_cad_nurbs_rational_derivatives(
    datamunge_cad_NurbsControl homogeneous,
    void*                      out,
    size_t                     count) {
  if (!out || count > INT_MAX || count > SIZE_MAX / sizeof(datamunge_cad_Vec3d))
    return;
  memset(out, 0, count * sizeof(datamunge_cad_Vec3d));
  if (!count || !homogeneous.count || !homogeneous.data)
    return;
  const double w0 = control_at(homogeneous, 0).w;
  if (w0 == 0.0)
    return;
  for (size_t k = 0; k < count; ++k) {
    datamunge_cad_Vec3d value = {0, 0, 0};
    if (k < homogeneous.count)
      value = datamunge_cad_Vec4d_weighted(control_at(homogeneous, k));
    for (size_t i = 1; i <= k; ++i) {
      const double        wi = i < homogeneous.count ? control_at(homogeneous, i).w : 0.0;
      datamunge_cad_Vec3d previous;
      memcpy(&previous, (const unsigned char*)out + (k - i) * sizeof(previous), sizeof(previous));
      value = datamunge_cad_Vec3d_subtract(
          value, datamunge_cad_Vec3d_scale(previous, nurbs_binomial((int)k, (int)i) * wi));
    }
    value = datamunge_cad_Vec3d_divide(value, w0);
    memcpy((unsigned char*)out + k * sizeof(value), &value, sizeof(value));
  }
}

datamunge_status datamunge_cad_nurbs_surface_point(
    int                        degree_u,
    int                        degree_v,
    datamunge_cvec_f64         knots_u,
    datamunge_cvec_f64         knots_v,
    datamunge_cad_NurbsControl control,
    int                        count_u,
    int                        count_v,
    double                     u,
    double                     v,
    datamunge_cad_Vec4d*       point) {
  if (!point)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing NURBS surface point output");
  const int           span_u = find_span(degree_u, knots_u, u, count_u);
  const int           span_v = find_span(degree_v, knots_v, v, count_v);
  datamunge_cad_Vec4d sum    = {0, 0, 0, 0};
  if (span_u >= 0 && span_v >= 0) {
    if (!control.data || control.count > SIZE_MAX / sizeof(datamunge_cad_Vec4d) ||
        (size_t)count_u > control.count / (size_t)count_v)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS surface controls");
    double       local[96], *basis;
    const size_t cols_u = (size_t)degree_u + 1, cols_v = (size_t)degree_v + 1;
    const size_t max_cols = cols_u > cols_v ? cols_u : cols_v;
    DATAMUNGE_TRY(scratch_doubles(4, max_cols, local, sizeof(local) / sizeof(*local), &basis));
    double* basis_v = basis + max_cols;
    double* left    = basis_v + max_cols;
    double* right   = left + max_cols;
    basis_values(span_u, u, degree_u, knots_u, basis, left, right);
    basis_values(span_v, v, degree_v, knots_v, basis_v, left, right);
    const size_t first_u = (size_t)(span_u - degree_u);
    const size_t first_v = (size_t)(span_v - degree_v);
    for (size_t i = 0; i < cols_u; ++i) {
      datamunge_cad_Vec4d row   = {0, 0, 0, 0};
      const size_t        first = (first_u + i) * (size_t)count_v + first_v;
      for (size_t j = 0; j < cols_v; ++j)
        row = add_scaled(row, control, first + j, basis_v[j]);
      sum = datamunge_cad_Vec4d_add(sum, datamunge_cad_Vec4d_scale(row, basis[i]));
    }
    if (basis != local)
      datamunge_free(basis);
  }
  *point = sum;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_nurbs_surface_derivatives(
    int                        degree_u,
    int                        degree_v,
    datamunge_cvec_f64         knots_u,
    datamunge_cvec_f64         knots_v,
    datamunge_cad_NurbsControl control,
    int                        count_u,
    int                        count_v,
    double                     u,
    double                     v,
    void*                      out,
    size_t                     count) {
  if (!count)
    return DATAMUNGE_OK;
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing NURBS surface derivatives");
  if (count > SIZE_MAX / sizeof(datamunge_cad_Vec4d) / count)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NURBS surface derivative output is too large");
  const int span_u = find_span(degree_u, knots_u, u, count_u);
  const int span_v = find_span(degree_v, knots_v, v, count_v);
  if (span_u < 0 || span_v < 0) {
    memset(out, 0, count * count * sizeof(datamunge_cad_Vec4d));
    return DATAMUNGE_OK;
  }
  if (!control.data || control.count > SIZE_MAX / sizeof(datamunge_cad_Vec4d) ||
      (size_t)count_u > control.count / (size_t)count_v)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS surface controls");
  const size_t cols_u = (size_t)degree_u + 1, cols_v = (size_t)degree_v + 1;
  const size_t rows_u = cols_u < count ? cols_u : count;
  const size_t rows_v = cols_v < count ? cols_v : count;
  double       u_local[64], v_local[64], *ders_u, *ders_v;
  DATAMUNGE_TRY(
      scratch_doubles(rows_u, cols_u, u_local, sizeof(u_local) / sizeof(*u_local), &ders_u));
  datamunge_status status =
      scratch_doubles(rows_v, cols_v, v_local, sizeof(v_local) / sizeof(*v_local), &ders_v);
  if (status != DATAMUNGE_OK)
    goto release_u;
  datamunge_cad_Vec4d  small_row[16];
  datamunge_cad_Vec4d* temp = cols_v <= sizeof(small_row) / sizeof(*small_row)
                                  ? small_row
                                  : datamunge_calloc(cols_v, sizeof(*temp));
  if (!temp) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate NURBS surface derivative row");
    goto release_v;
  }

  status = datamunge_cad_nurbs_basis_derivatives(
      span_u, u, degree_u, knots_u, datamunge_mat_f64_of(ders_u, rows_u, cols_u));
  if (status != DATAMUNGE_OK)
    goto release_temp;
  status = datamunge_cad_nurbs_basis_derivatives(
      span_v, v, degree_v, knots_v, datamunge_mat_f64_of(ders_v, rows_v, cols_v));
  if (status != DATAMUNGE_OK)
    goto release_temp;

  memset(out, 0, count * count * sizeof(datamunge_cad_Vec4d));
  for (size_t k = 0; k < rows_u; ++k) {
    for (size_t s = 0; s < cols_v; ++s) {
      datamunge_cad_Vec4d row = {0, 0, 0, 0};
      for (size_t r = 0; r < cols_u; ++r) {
        const size_t i = (size_t)(span_u - degree_u) + r;
        const size_t j = (size_t)(span_v - degree_v) + s;
        row            = add_scaled(row, control, i * (size_t)count_v + j, ders_u[k * cols_u + r]);
      }
      temp[s] = row;
    }
    const size_t limit = count - k < rows_v ? count - k : rows_v;
    for (size_t l = 0; l < limit; ++l) {
      datamunge_cad_Vec4d sum = {0, 0, 0, 0};
      for (size_t s = 0; s < cols_v; ++s)
        sum = datamunge_cad_Vec4d_add(
            sum, datamunge_cad_Vec4d_scale(temp[s], ders_v[l * cols_v + s]));
      memcpy((unsigned char*)out + (k * count + l) * sizeof(sum), &sum, sizeof(sum));
    }
  }
release_temp:
  if (temp != small_row)
    datamunge_free(temp);
release_v:
  if (ders_v != v_local)
    datamunge_free(ders_v);
release_u:
  if (ders_u != u_local)
    datamunge_free(ders_u);
  return status;
}

/** @brief Reads an already-computed Euclidean derivative from a packed output buffer. */
static datamunge_cad_Vec3d derivative_at(const void* out, size_t i) {
  datamunge_cad_Vec3d value;
  memcpy(&value, (const unsigned char*)out + i * sizeof(value), sizeof(value));
  return value;
}

/** @brief Reads a weight derivative in the square source order, defaulting missing entries to zero.
 */
static double
surface_weight(const datamunge_cad_NurbsControl* homogeneous, size_t rows, size_t i, size_t j) {
  if (i >= rows || j >= rows || j >= homogeneous[i].count || !homogeneous[i].data)
    return 0.0;
  return control_at(homogeneous[i], j).w;
}

void datamunge_cad_nurbs_rational_surface_derivatives(
    const datamunge_cad_NurbsControl* homogeneous,
    size_t                            rows,
    void*                             out,
    size_t                            count) {
  if (!out || !count || count > INT_MAX || count > SIZE_MAX / sizeof(datamunge_cad_Vec3d) / count)
    return;
  memset(out, 0, count * count * sizeof(datamunge_cad_Vec3d));
  if (!homogeneous || !rows)
    return;
  const double w00 = surface_weight(homogeneous, rows, 0, 0);
  if (w00 == 0.0)
    return;
  for (size_t k = 0; k < count; ++k) {
    for (size_t l = 0; l < count - k; ++l) {
      datamunge_cad_Vec3d value = {0, 0, 0};
      if (k < rows && l < homogeneous[k].count && homogeneous[k].data)
        value = datamunge_cad_Vec4d_weighted(control_at(homogeneous[k], l));
      for (size_t j = 1; j <= l; ++j)
        value = datamunge_cad_Vec3d_subtract(
            value,
            datamunge_cad_Vec3d_scale(
                derivative_at(out, k * count + l - j),
                nurbs_binomial((int)l, (int)j) * surface_weight(homogeneous, rows, 0, j)));
      for (size_t i = 1; i <= k; ++i) {
        const double factor = nurbs_binomial((int)k, (int)i);
        value               = datamunge_cad_Vec3d_subtract(
            value,
            datamunge_cad_Vec3d_scale(
                derivative_at(out, (k - i) * count + l),
                factor * surface_weight(homogeneous, rows, i, 0)));
        datamunge_cad_Vec3d inner = {0, 0, 0};
        for (size_t j = 1; j <= l; ++j)
          inner = datamunge_cad_Vec3d_add(
              inner,
              datamunge_cad_Vec3d_scale(
                  derivative_at(out, (k - i) * count + l - j),
                  nurbs_binomial((int)l, (int)j) * surface_weight(homogeneous, rows, i, j)));
        value = datamunge_cad_Vec3d_subtract(value, datamunge_cad_Vec3d_scale(inner, factor));
      }
      value = datamunge_cad_Vec3d_divide(value, w00);
      memcpy((unsigned char*)out + (k * count + l) * sizeof(value), &value, sizeof(value));
    }
  }
}

datamunge_status datamunge_cad_nurbs_surface_iso_controls(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    int                        count_u,
    int                        count_v,
    int                        fix_u,
    double                     parameter,
    void*                      out,
    int*                       found) {
  if (!found)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing NURBS iso-curve result");
  *found         = 0;
  const int span = find_span(degree, knots, parameter, fix_u ? count_u : count_v);
  if (span < 0)
    return DATAMUNGE_OK;
  if ((fix_u ? count_v : count_u) == 0) {
    *found = 1;
    return DATAMUNGE_OK;
  }
  if (!out || !control.data || count_u <= 0 || count_v <= 0 ||
      control.count > SIZE_MAX / sizeof(datamunge_cad_Vec4d) ||
      (size_t)count_u > control.count / (size_t)count_v)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS iso-curve controls");

  double       local[48], *basis;
  const size_t width = (size_t)degree + 1;
  DATAMUNGE_TRY(scratch_doubles(3, width, local, sizeof(local) / sizeof(*local), &basis));
  basis_values(span, parameter, degree, knots, basis, basis + width, basis + 2 * width);
  const size_t count = (size_t)(fix_u ? count_v : count_u);
  const size_t first = (size_t)(span - degree);
  for (size_t i = 0; i < count; ++i) {
    datamunge_cad_Vec4d sum = {0, 0, 0, 0};
    for (size_t j = 0; j < width; ++j) {
      const size_t index =
          fix_u ? (first + j) * (size_t)count_v + i : i * (size_t)count_v + first + j;
      sum = add_scaled(sum, control, index, basis[j]);
    }
    memcpy((unsigned char*)out + i * sizeof(sum), &sum, sizeof(sum));
  }
  if (basis != local)
    datamunge_free(basis);
  *found = 1;
  return DATAMUNGE_OK;
}

void datamunge_cad_nurbs_edit_free(datamunge_cad_NurbsEdit* edit) {
  if (!edit)
    return;
  datamunge_free(edit->knots);
  datamunge_free(edit->control);
  *edit = (datamunge_cad_NurbsEdit){0};
}

void datamunge_cad_nurbs_bezier_free(datamunge_cad_NurbsBezier* result) {
  if (!result)
    return;
  datamunge_free(result->controls);
  datamunge_free(result->breakpoints);
  *result = (datamunge_cad_NurbsBezier){0};
}

/** @brief Allocates zero-initialized buffers without publishing a partially allocated edit. */
static datamunge_status allocate_edit(size_t knots, size_t controls, datamunge_cad_NurbsEdit* out) {
  if (knots > SIZE_MAX / sizeof(double) || controls > SIZE_MAX / sizeof(datamunge_cad_Vec4d))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NURBS edit is too large");
  datamunge_cad_NurbsEdit work = {NULL, knots, NULL, controls};
  work.knots                   = datamunge_calloc(knots, sizeof(*work.knots));
  work.control                 = datamunge_calloc(controls, sizeof(*work.control));
  if (!work.knots || !work.control) {
    datamunge_cad_nurbs_edit_free(&work);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate NURBS edit");
  }
  *out = work;
  return DATAMUNGE_OK;
}

/** @brief Borrows temporary storage if it can hold both edit arrays. */
static datamunge_status allocate_edit_scratch(
    size_t                            knots,
    size_t                            controls,
    const datamunge_cad_NurbsScratch* scratch,
    datamunge_cad_NurbsEdit*          out) {
  if (!scratch || knots > scratch->knot_capacity || controls > scratch->control_capacity)
    return allocate_edit(knots, controls, out);
  *out = (datamunge_cad_NurbsEdit){scratch->knots, knots, scratch->control, controls};
  return DATAMUNGE_OK;
}

/** @brief Counts equal knots adjacent to a span in a sorted vector. */
static int knot_multiplicity(datamunge_cvec_f64 knots, int span, double u) {
  int count = 0;
  for (size_t i = (size_t)span + 1; i > 0 && datamunge_cvec_f64_get(knots, i - 1) == u; --i) {
    ++count;
  }
  for (size_t i = (size_t)span + 1; i < knots.size && datamunge_cvec_f64_get(knots, i) == u; ++i) {
    ++count;
  }
  return count;
}

/** @brief Allocates packed homogeneous scratch, using caller stack storage when possible. */
static datamunge_cad_Vec4d*
scratch_controls(size_t count, datamunge_cad_Vec4d* local, size_t capacity) {
  return count <= capacity ? local : datamunge_calloc(count, sizeof(*local));
}

/** @brief Applies the local A5.1 insertion recurrence to an already allocated result. */
static void insert_controls(
    int                        degree,
    int                        k,
    int                        s,
    int                        r,
    double                     u,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    datamunge_cad_NurbsEdit*   work,
    datamunge_cad_Vec4d*       temp) {
  copy_knots(work->knots, knots, 0, (size_t)k + 1);
  for (int i = 1; i <= r; ++i)
    work->knots[k + i] = u;
  copy_knots(work->knots + k + r + 1, knots, (size_t)k + 1, knots.size - (size_t)k - 1);

  const size_t scalar = sizeof(datamunge_cad_Vec4d);
  const size_t first  = (size_t)(k - s);
  memcpy(work->control, control.data, ((size_t)(k - degree) + 1) * scalar);
  memcpy(
      (unsigned char*)work->control + (first + (size_t)r) * scalar,
      (const unsigned char*)control.data + first * scalar,
      (control.count - first) * scalar);
  for (int i = 0; i <= degree - s; ++i)
    temp[i] = control_at(control, (size_t)(k - degree + i));

  int l = 0;
  for (int j = 1; j <= r; ++j) {
    l = k - degree + j;
    for (int i = 0; i <= degree - j - s; ++i) {
      const double lower       = datamunge_cvec_f64_get(knots, (size_t)(l + i));
      const double denominator = datamunge_cvec_f64_get(knots, (size_t)(i + k + 1)) - lower;
      const double alpha       = denominator != 0.0 ? (u - lower) / denominator : 0.0;
      temp[i]                  = blend_controls(temp[i + 1], temp[i], alpha);
    }
    put_control(work->control, (size_t)(l), temp[0]);
    put_control(work->control, (size_t)(k + r - j - s), temp[degree - j - s]);
  }
  for (int i = l + 1; i < k - s; ++i)
    put_control(work->control, (size_t)(i), temp[i - l]);
}

datamunge_status datamunge_cad_nurbs_insert_scratch(
    int                               degree,
    datamunge_cvec_f64                knots,
    datamunge_cad_NurbsControl        control,
    double                            u,
    int                               multiplicity,
    const datamunge_cad_NurbsScratch* scratch,
    datamunge_cad_NurbsEdit*          out) {
  if (!out || (multiplicity > 0 && !edit_shape(degree, knots, control)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS insertion views");
  if (multiplicity <= 0) {
    *out = (datamunge_cad_NurbsEdit){0};
    return DATAMUNGE_OK;
  }
  const int                    count  = (int)control.count;
  const int                    span   = find_span(degree, knots, u, count);
  const datamunge_cad_Interval domain = datamunge_cad_nurbs_knot_domain(knots, degree, count);
  if (span < 0 || !(u >= domain.lo && u <= domain.hi))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "NURBS insertion knot is outside the domain");
  const int existing  = knot_multiplicity(knots, span, u);
  const int available = degree - existing;
  const int r         = multiplicity < available ? multiplicity : available;
  if (r <= 0) {
    *out = (datamunge_cad_NurbsEdit){0};
    return DATAMUNGE_OK;
  }
  if (knots.size + (size_t)r >= INT_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NURBS insertion is too large");
  datamunge_cad_NurbsEdit work;
  DATAMUNGE_TRY(
      allocate_edit_scratch(knots.size + (size_t)r, control.count + (size_t)r, scratch, &work));
  datamunge_cad_Vec4d  local[32];
  datamunge_cad_Vec4d* temp = scratch_controls((size_t)available + 1, local, 32);
  if (!temp) {
    if (!scratch || work.knots != scratch->knots)
      datamunge_cad_nurbs_edit_free(&work);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate NURBS insertion workspace");
  }
  insert_controls(degree, span, existing, r, u, knots, control, &work, temp);
  if (temp != local)
    datamunge_free(temp);
  *out = work;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_nurbs_insert_knot(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    double                     u,
    int                        multiplicity,
    datamunge_cad_NurbsEdit*   out) {
  return datamunge_cad_nurbs_insert_scratch(degree, knots, control, u, multiplicity, NULL, out);
}

datamunge_status datamunge_cad_nurbs_refine_scratch(
    int                               degree,
    datamunge_cvec_f64                knots,
    datamunge_cad_NurbsControl        control,
    datamunge_cvec_f64                additions,
    const datamunge_cad_NurbsScratch* scratch,
    datamunge_cad_NurbsEdit*          out) {
  if (!out || (additions.size && (!additions.data || !edit_shape(degree, knots, control))))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS refinement views");
  if (!additions.size) {
    *out = (datamunge_cad_NurbsEdit){0};
    return DATAMUNGE_OK;
  }
  if (additions.size >= INT_MAX - knots.size)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NURBS refinement is too large");
  double local[64], *sorted;
  DATAMUNGE_TRY(scratch_doubles(additions.size, 1, local, 64, &sorted));
  datamunge_status status = DATAMUNGE_OK;
  int              a, b;
  if (!prepare_refinement(degree, knots, control, additions, sorted, &a, &b)) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS refinement knot or span");
    goto done;
  }
  datamunge_cad_NurbsEdit work;
  status = allocate_edit_scratch(
      knots.size + additions.size, control.count + additions.size, scratch, &work);
  if (status != DATAMUNGE_OK)
    goto done;
  refine_controls(degree, knots, control, sorted, additions.size, a, b, work.knots, work.control);
  *out = work;

done:
  if (sorted != local)
    datamunge_free(sorted);
  return status;
}

datamunge_status datamunge_cad_nurbs_refine_knots(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    datamunge_cvec_f64         additions,
    datamunge_cad_NurbsEdit*   out) {
  return datamunge_cad_nurbs_refine_scratch(degree, knots, control, additions, NULL, out);
}

/** @brief Returns the distance between two homogeneous positions. */
static double control_distance(datamunge_cad_Vec4d a, datamunge_cad_Vec4d b) {
  const double dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z, dw = a.w - b.w;
  return sqrt(dx * dx + dy * dy + dz * dz + dw * dw);
}

datamunge_status datamunge_cad_nurbs_remove_knot(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    double                     u,
    int                        times,
    double                     tolerance,
    int*                       removed_out,
    datamunge_cad_NurbsEdit*   out) {
  if (!out || !removed_out || (times > 0 && !edit_shape(degree, knots, control)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS removal views");
  if (times <= 0) {
    *removed_out = 0;
    *out         = (datamunge_cad_NurbsEdit){0};
    return DATAMUNGE_OK;
  }
  const int                    n = (int)control.count - 1, m = (int)knots.size - 1;
  const datamunge_cad_Interval domain = datamunge_cad_nurbs_knot_domain(knots, degree, n + 1);
  int                          r = -1, s = 0;
  if (u > domain.lo && u < domain.hi) {
    for (int i = 0; i <= m; ++i) {
      if (datamunge_cvec_f64_get(knots, (size_t)i) == u) {
        r = i;
        ++s;
      }
    }
  }
  if (s == 0) {
    *removed_out = 0;
    *out         = (datamunge_cad_NurbsEdit){0};
    return DATAMUNGE_OK;
  }
  if (r > n || r < degree + s || s > degree)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS removal span");
  if (times > s)
    times = s;
  if (times > n - degree)
    times = n - degree;

  datamunge_cad_NurbsEdit work;
  DATAMUNGE_TRY(allocate_edit(knots.size, control.count, &work));
  copy_knots(work.knots, knots, 0, knots.size);
  memcpy(work.control, control.data, control.count * sizeof(*work.control));
  datamunge_cad_Vec4d  local[32];
  datamunge_cad_Vec4d* temp = scratch_controls(2 * (size_t)degree + 1, local, 32);
  if (!temp) {
    datamunge_cad_nurbs_edit_free(&work);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate NURBS removal workspace");
  }
  const int order   = degree + 1;
  const int fout    = (int)((2 * (int64_t)r - s - degree) / 2);
  int       last    = r - s;
  int       first   = r - degree;
  int       removed = 0;
  for (int t = 0; t < times; ++t) {
    const int off        = first - 1;
    temp[0]              = work.control[off];
    temp[last + 1 - off] = work.control[last + 1];
    int i                = first;
    int j                = last;
    int ii               = 1;
    int jj               = last - off;
    int can_remove       = 0;
    while (j - i > t) {
      const double alfi = (u - work.knots[i]) / (work.knots[i + order + t] - work.knots[i]);
      const double alfj = (u - work.knots[j - t]) / (work.knots[j + order] - work.knots[j - t]);
      temp[ii]          = datamunge_cad_Vec4d_scale(
          datamunge_cad_Vec4d_subtract(
              work.control[i], datamunge_cad_Vec4d_scale(temp[ii - 1], 1.0 - alfi)),
          1.0 / alfi);
      temp[jj] = datamunge_cad_Vec4d_scale(
          datamunge_cad_Vec4d_subtract(
              work.control[j], datamunge_cad_Vec4d_scale(temp[jj + 1], alfj)),
          1.0 / (1.0 - alfj));
      ++i;
      ++ii;
      --j;
      --jj;
    }
    if (j - i < t) {
      can_remove = control_distance(temp[ii - 1], temp[jj + 1]) <= tolerance;
    } else {
      const double alfi = (u - work.knots[i]) / (work.knots[i + order + t] - work.knots[i]);
      const datamunge_cad_Vec4d reconstructed =
          blend_controls(temp[ii + t + 1], temp[ii - 1], alfi);
      can_remove = control_distance(work.control[i], reconstructed) <= tolerance;
    }
    if (!can_remove)
      break;

    i = first;
    j = last;
    while (j - i > t) {
      work.control[i] = temp[i - off];
      work.control[j] = temp[j - off];
      ++i;
      --j;
    }
    --first;
    ++last;
    ++removed;
  }
  if (temp != local)
    datamunge_free(temp);
  if (removed) {
    for (int k = r + 1; k <= m; ++k)
      work.knots[k - removed] = work.knots[k];
    work.knot_count = (size_t)(m + 1 - removed);

    int j = fout;
    int i = j;
    for (int k = 1; k < removed; ++k) {
      if (k % 2 == 1) {
        ++i;
      } else {
        --j;
      }
    }
    for (int k = i + 1; k <= n; ++k) {
      work.control[j] = work.control[k];
      ++j;
    }
    work.control_count = (size_t)(n + 1 - removed);
  } else {
    datamunge_cad_nurbs_edit_free(&work);
  }
  *removed_out = removed;
  *out         = work;
  return DATAMUNGE_OK;
}

/** @brief Chooses the smaller spline index. */
static int min_index(int a, int b) {
  return a < b ? a : b;
}

/** @brief Clips a spline index at zero. */
static int max_zero(int a) {
  return a > 0 ? a : 0;
}

/** @brief Checks that the shape-edit recurrence can terminate at the right clamp. */
static int right_clamped(datamunge_cvec_f64 knots, int degree) {
  const size_t last     = knots.size - 1;
  const double endpoint = datamunge_cvec_f64_get(knots, last);
  for (size_t i = 1; i <= (size_t)degree; ++i) {
    if (datamunge_cvec_f64_get(knots, last - i) != endpoint)
      return 0;
  }
  return 1;
}

datamunge_status datamunge_cad_nurbs_elevate_scratch(
    int                               p,
    datamunge_cvec_f64                knots,
    datamunge_cad_NurbsControl        control,
    int                               times,
    const datamunge_cad_NurbsScratch* scratch,
    datamunge_cad_NurbsEdit*          out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing NURBS elevation output");
  if (times <= 0) {
    *out = (datamunge_cad_NurbsEdit){0};
    return DATAMUNGE_OK;
  }
  if (!edit_shape(p, knots, control) || p > 40 || times > 40 - p || !right_clamped(knots, p))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid clamped spline or degree above 40");
  const int m = (int)knots.size - 1, ph = p + times, ph2 = ph / 2;

  // Each original span can add at most times knots, plus elevated end clamps.
  const size_t tail = 3 * ((size_t)ph + 1) + 8;
  if (control.count > (INT_MAX - tail) / ((size_t)times + 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NURBS elevation is too large");
  const size_t            capacity = control.count * ((size_t)times + 1) + tail;
  datamunge_cad_NurbsEdit work;
  DATAMUNGE_TRY(allocate_edit_scratch(capacity, capacity, scratch, &work));
  void*               qw = work.control;
  double*             uh = work.knots;
  double              bezalfs[41][41];
  datamunge_cad_Vec4d bpts[41] = {{0}}, ebpts[41] = {{0}}, next_bpts[41] = {{0}};
  double              alfs[41] = {0.0};
  bezalfs[0][0]                = 1.0;
  bezalfs[ph][p]               = 1.0;
  for (int i = 1; i <= ph2; ++i) {
    const double inv = 1.0 / nurbs_binomial(ph, i);
    const int    mpi = min_index(p, i);
    for (int j = max_zero(i - times); j <= mpi; ++j) {
      bezalfs[i][j] = inv * nurbs_binomial(p, j) * nurbs_binomial(times, i - j);
    }
  }
  for (int i = ph2 + 1; i <= ph - 1; ++i) {
    const int mpi = min_index(p, i);
    for (int j = max_zero(i - times); j <= mpi; ++j) {
      bezalfs[i][j] = bezalfs[ph - i][p - j];
    }
  }

  int    mh   = ph;
  int    kind = ph + 1;
  int    r    = -1;
  int    a    = p;
  int    b    = p + 1;
  int    cind = 1;
  double ua   = datamunge_cvec_f64_get(knots, (size_t)(0));
  put_control(qw, (size_t)(0), control_at(control, (size_t)(0)));
  for (int i = 0; i <= ph; ++i)
    uh[i] = ua;
  for (int i = 0; i <= p; ++i)
    bpts[i] = control_at(control, (size_t)(i));

  while (b < m) {
    int i = b;
    while (b < m && datamunge_cvec_f64_get(knots, (size_t)(b)) ==
                        datamunge_cvec_f64_get(knots, (size_t)(b + 1)))
      ++b;
    const int mul   = b - i + 1;
    mh              = mh + mul + times;
    const double ub = datamunge_cvec_f64_get(knots, (size_t)(b));
    if (!(ub > ua) || (b < m && mul > p)) {
      if (!scratch || work.knots != scratch->knots)
        datamunge_cad_nurbs_edit_free(&work);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS elevation knot sequence");
    }
    const int oldr = r;
    r              = p - mul;
    const int lbz  = (oldr > 0) ? ((oldr + 2) / 2) : 1;
    const int rbz  = (r > 0) ? (ph - (r + 1) / 2) : ph;

    if (r > 0) {
      const double numer = ub - ua;
      for (int k = p; k > mul; --k)
        alfs[k - mul - 1] = numer / (datamunge_cvec_f64_get(knots, (size_t)(a + k)) - ua);
      for (int j = 1; j <= r; ++j) {
        const int save = r - j;
        const int sj   = mul + j;
        for (int k = p; k >= sj; --k) {
          bpts[k] = blend_controls(bpts[k], bpts[k - 1], alfs[k - sj]);
        }
        next_bpts[save] = bpts[p];
      }
    }
    for (int e = lbz; e <= ph; ++e) {
      ebpts[e]      = (datamunge_cad_Vec4d){0, 0, 0, 0};
      const int mpi = min_index(p, e);
      for (int j = max_zero(e - times); j <= mpi; ++j) {
        ebpts[e] =
            datamunge_cad_Vec4d_add(ebpts[e], datamunge_cad_Vec4d_scale(bpts[j], bezalfs[e][j]));
      }
    }

    if (oldr > 1) {
      int          first = kind - 2;
      int          last  = kind;
      const double den   = ub - ua;
      const double bet   = (ub - uh[kind - 1]) / den;
      for (int tr = 1; tr < oldr; ++tr) {
        int ii = first;
        int jj = last;
        int kj = jj - kind + 1;
        while (jj - ii > tr) {
          if (ii < cind) {
            const double alf = (ub - uh[ii]) / (ua - uh[ii]);
            put_control(
                qw,
                (size_t)(ii),
                blend_controls(
                    get_control(qw, (size_t)(ii)), get_control(qw, (size_t)(ii - 1)), alf));
          }
          if (jj >= lbz) {
            if (jj - tr <= kind - ph + oldr) {
              const double gam = (ub - uh[jj - tr]) / den;
              ebpts[kj]        = blend_controls(ebpts[kj], ebpts[kj + 1], gam);
            } else {
              ebpts[kj] = blend_controls(ebpts[kj], ebpts[kj + 1], bet);
            }
          }
          ++ii;
          --jj;
          --kj;
        }
        --first;
        ++last;
      }
    }

    if (a != p) {
      for (int e = 0; e < ph - oldr; ++e) {
        uh[kind] = ua;
        ++kind;
      }
    }
    for (int j = lbz; j <= rbz; ++j) {
      put_control(qw, (size_t)(cind), ebpts[j]);
      ++cind;
    }
    if (b < m) {
      for (int j = 0; j < r; ++j)
        bpts[j] = next_bpts[j];
      for (int j = r; j <= p; ++j)
        bpts[j] = control_at(control, (size_t)(b - p + j));
      a = b;
      ++b;
      ua = ub;
    } else {
      for (int e = 0; e <= ph; ++e)
        uh[kind + e] = ub;
    }
  }

  const int nh = mh - ph - 1;

  work.control_count = (size_t)nh + 1;
  work.knot_count    = (size_t)nh + (size_t)ph + 2;
  *out               = work;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_nurbs_elevate_degree(
    int                        p,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    int                        times,
    datamunge_cad_NurbsEdit*   out) {
  return datamunge_cad_nurbs_elevate_scratch(p, knots, control, times, NULL, out);
}

datamunge_status datamunge_cad_nurbs_decompose_curve(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    datamunge_cad_NurbsBezier* out) {
  if (!out || !edit_shape(degree, knots, control) || !right_clamped(knots, degree))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid clamped NURBS decomposition views");
  DATAMUNGE_TRY(datamunge_cad_nurbs_validate_knots(knots, degree, (int)control.count));
  const int    m        = (int)knots.size - 1;
  const size_t capacity = control.count - (size_t)degree;
  const size_t width    = (size_t)degree + 1;
  if (capacity > SIZE_MAX / sizeof(datamunge_cad_Vec4d) / width)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NURBS decomposition is too large");
  const datamunge_cad_Interval domain =
      datamunge_cad_nurbs_knot_domain(knots, degree, (int)control.count);
  datamunge_cad_NurbsBezier work = {0};
  datamunge_cad_Vec4d       local[32];
  datamunge_cad_Vec4d*      current = scratch_controls(2 * width, local, 32);
  double                    alphas_local[16], *alphas = NULL;
  datamunge_status          status = scratch_doubles(width, 1, alphas_local, 16, &alphas);
  if (status != DATAMUNGE_OK)
    goto done;
  work.controls    = datamunge_alloc(capacity * width * sizeof(*work.controls));
  work.breakpoints = datamunge_calloc(capacity + 2, sizeof(*work.breakpoints));
  if (!current || !work.controls || !work.breakpoints) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate NURBS decomposition");
    goto done;
  }
  datamunge_cad_Vec4d* next = current + width;
  int                  a    = degree;
  int                  b    = degree + 1;
  for (int i = 0; i <= degree; ++i)
    current[i] = control_at(control, (size_t)i);
  work.breakpoints[work.breakpoint_count++] = domain.lo;
  while (b < m) {
    int i = b;
    while (b < m && datamunge_cvec_f64_get(knots, (size_t)(b + 1)) ==
                        datamunge_cvec_f64_get(knots, (size_t)(b)))
      ++b;
    const int multiplicity = b - i + 1;
    if (multiplicity < degree) {
      const double numer =
          datamunge_cvec_f64_get(knots, (size_t)(b)) - datamunge_cvec_f64_get(knots, (size_t)(a));
      for (int j = degree; j > multiplicity; --j) {
        alphas[j - multiplicity - 1] = numer / (datamunge_cvec_f64_get(knots, (size_t)(a + j)) -
                                                datamunge_cvec_f64_get(knots, (size_t)(a)));
      }
      const int r = degree - multiplicity;
      for (int j = 1; j <= r; ++j) {
        const int save = r - j;
        const int s    = multiplicity + j;
        for (int k = degree; k >= s; --k) {
          const double alpha = alphas[k - s];
          current[k]         = blend_controls(current[k], current[k - 1], alpha);
        }
        if (b < m)
          next[save] = current[degree];
      }
    }
    memcpy(work.controls + work.segment_count * width, current, width * sizeof(*current));
    ++work.segment_count;
    work.breakpoints[work.breakpoint_count++] = datamunge_cvec_f64_get(knots, (size_t)b);
    if (b < m) {
      for (int j = degree - multiplicity; j <= degree; ++j)
        current[j] = control_at(control, (size_t)(b - degree + j));
      for (int j = 0; j < degree - multiplicity; ++j)
        current[j] = next[j];
      a = b;
      ++b;
    }
  }
  if (work.breakpoints[work.breakpoint_count - 1] != domain.hi)
    work.breakpoints[work.breakpoint_count++] = domain.hi;
  *out = work;

done:
  if (current != local)
    datamunge_free(current);
  if (alphas != alphas_local)
    datamunge_free(alphas);
  if (status != DATAMUNGE_OK)
    datamunge_cad_nurbs_bezier_free(&work);
  return status;
}

datamunge_status datamunge_cad_nurbs_split_curve(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    double                     u,
    datamunge_cad_NurbsEdit*   left,
    datamunge_cad_NurbsEdit*   right) {
  if (!left || !right || left == right || !edit_shape(degree, knots, control))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS split views");
  const datamunge_cad_Interval domain =
      datamunge_cad_nurbs_knot_domain(knots, degree, (int)control.count);
  if (!(u > domain.lo && u < domain.hi))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "NURBS split parameter must lie inside the domain");
  datamunge_cad_NurbsEdit inserted;
  DATAMUNGE_TRY(datamunge_cad_nurbs_insert_knot(degree, knots, control, u, degree, &inserted));
  if (inserted.control_count) {
    knots   = datamunge_cvec_f64_of(inserted.knots, inserted.knot_count);
    control = (datamunge_cad_NurbsControl){inserted.control, inserted.control_count};
  }

  datamunge_cad_NurbsEdit a = {0}, b = {0};
  const int               span   = find_span(degree, knots, u, (int)control.count);
  datamunge_status        status = DATAMUNGE_OK;
  if (span < degree) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS split span");
    goto done;
  }
  const size_t split = (size_t)(span - degree);
  const size_t start = split + (size_t)degree + 1;
  status             = allocate_edit(start + 1, split + 1, &a);
  if (status != DATAMUNGE_OK)
    goto done;
  status = allocate_edit(knots.size - start + (size_t)degree + 1, control.count - split, &b);
  if (status != DATAMUNGE_OK)
    goto done;
  copy_knots(a.knots, knots, 0, start);
  a.knots[start] = u;
  for (int j = 0; j <= degree; ++j)
    b.knots[j] = u;
  copy_knots(b.knots + degree + 1, knots, start, knots.size - start);
  memcpy(a.control, control.data, a.control_count * sizeof(*a.control));
  memcpy(
      b.control,
      (const unsigned char*)control.data + split * sizeof(*b.control),
      b.control_count * sizeof(*b.control));
  *left  = a;
  *right = b;

done:
  if (status != DATAMUNGE_OK) {
    datamunge_cad_nurbs_edit_free(&a);
    datamunge_cad_nurbs_edit_free(&b);
  }
  datamunge_cad_nurbs_edit_free(&inserted);
  return status;
}

void datamunge_cad_nurbs_reverse_curve(datamunge_vec_f64 knots, void* control, size_t count) {
  if (knots.size && knots.data) {
    const double sum =
        *datamunge_vec_f64_at(knots, 0) + *datamunge_vec_f64_at(knots, knots.size - 1);
    for (size_t i = 0; i < knots.size / 2; ++i) {
      double*      a         = datamunge_vec_f64_at(knots, i);
      double*      b         = datamunge_vec_f64_at(knots, knots.size - 1 - i);
      const double reflected = sum - *a;
      *a                     = sum - *b;
      *b                     = reflected;
    }
    if (knots.size % 2) {
      double* mid = datamunge_vec_f64_at(knots, knots.size / 2);
      *mid        = sum - *mid;
    }
  }
  if (control && count <= SIZE_MAX / sizeof(datamunge_cad_Vec4d)) {
    unsigned char* data = control;
    for (size_t i = 0; i < count / 2; ++i) {
      datamunge_cad_Vec4d saved;
      unsigned char*      a = data + i * sizeof(saved);
      unsigned char*      b = data + (count - 1 - i) * sizeof(saved);
      memcpy(&saved, a, sizeof(saved));
      memcpy(a, b, sizeof(saved));
      memcpy(b, &saved, sizeof(saved));
    }
  }
}

datamunge_status datamunge_cad_nurbs_insert_surface_knot(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    int                        count_u,
    int                        count_v,
    int                        in_u,
    double                     u,
    int                        multiplicity,
    datamunge_cad_NurbsEdit*   out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing NURBS surface insertion output");
  if (multiplicity <= 0) {
    *out = (datamunge_cad_NurbsEdit){0};
    return DATAMUNGE_OK;
  }
  if (count_u <= 0 || count_v <= 0 || !control.data ||
      control.count > SIZE_MAX / sizeof(datamunge_cad_Vec4d) ||
      (size_t)count_u > control.count / (size_t)count_v)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS surface insertion views");
  const int width = in_u ? count_u : count_v, lines = in_u ? count_v : count_u;
  if (!edit_shape(degree, knots, (datamunge_cad_NurbsControl){control.data, (size_t)width}))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS surface insertion knots");
  const int                    span   = find_span(degree, knots, u, width);
  const datamunge_cad_Interval domain = datamunge_cad_nurbs_knot_domain(knots, degree, width);
  if (span < 0 || !(u >= domain.lo && u <= domain.hi))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "NURBS surface insertion knot is outside the domain");
  const int existing  = knot_multiplicity(knots, span, u);
  const int available = degree - existing;
  const int r         = multiplicity < available ? multiplicity : available;
  if (r <= 0) {
    *out = (datamunge_cad_NurbsEdit){0};
    return DATAMUNGE_OK;
  }
  const size_t new_width = (size_t)width + (size_t)r;
  if (knots.size + (size_t)r >= INT_MAX || new_width > SIZE_MAX / (size_t)lines)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NURBS surface insertion is too large");

  datamunge_cad_NurbsEdit work = {0}, line    = {0};
  datamunge_cad_Vec4d     local[64], *scratch = NULL;
  datamunge_status status = allocate_edit(knots.size + (size_t)r, new_width * (size_t)lines, &work);
  if (status != DATAMUNGE_OK)
    goto done;
  status = allocate_edit(work.knot_count, new_width, &line);
  if (status != DATAMUNGE_OK)
    goto done;
  const size_t gather_count = in_u ? (size_t)width : 0;
  scratch                   = scratch_controls((size_t)available + 1 + gather_count, local, 64);
  if (!scratch) {
    status =
        datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate NURBS surface insertion workspace");
    goto done;
  }
  datamunge_cad_Vec4d* gathered = scratch + (size_t)available + 1;
  for (size_t i = 0; i < (size_t)lines; ++i) {
    datamunge_cad_NurbsControl source;
    source.count = (size_t)width;
    if (in_u) {
      for (size_t j = 0; j < (size_t)width; ++j)
        gathered[j] = control_at(control, j * (size_t)count_v + i);
      source.data = gathered;
    } else {
      source.data = (const unsigned char*)control.data + i * (size_t)width * sizeof(*line.control);
    }
    insert_controls(degree, span, existing, r, u, knots, source, &line, scratch);
    for (size_t j = 0; j < new_width; ++j) {
      const size_t k  = in_u ? j * (size_t)count_v + i : i * new_width + j;
      work.control[k] = line.control[j];
    }
  }
  memcpy(work.knots, line.knots, work.knot_count * sizeof(*work.knots));
  *out = work;

done:
  if (scratch != local)
    datamunge_free(scratch);
  datamunge_cad_nurbs_edit_free(&line);
  if (status != DATAMUNGE_OK)
    datamunge_cad_nurbs_edit_free(&work);
  return status;
}

/** @brief Reads a packed Cartesian sample without aliasing its caller's type. */
static datamunge_cad_Vec3d sample_at(const void* points, size_t i) {
  datamunge_cad_Vec3d value;
  memcpy(&value, (const unsigned char*)points + i * sizeof(value), sizeof(value));
  return value;
}

/** @brief Assigns evenly spaced values to a nonempty parameter view. */
static void linear_parameters(datamunge_vec_f64 out) {
  const double denominator = (double)(out.size - 1);
  for (size_t i = 0; i < out.size; ++i)
    *datamunge_vec_f64_at(out, i) = (double)i / denominator;
}

datamunge_status datamunge_cad_nurbs_parameters(
    const void*                         points,
    datamunge_cad_NurbsParameterization kind,
    datamunge_vec_f64                   out) {
  const size_t count = out.size;
  if (!count)
    return DATAMUNGE_OK;
  if (!out.data || !points || count > SIZE_MAX / sizeof(datamunge_cad_Vec3d))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS sample views");
  *datamunge_vec_f64_at(out, 0) = 0.0;
  if (count == 1)
    return DATAMUNGE_OK;
  if (kind == DATAMUNGE_CAD_NURBS_UNIFORM) {
    linear_parameters(out);
    return DATAMUNGE_OK;
  }
  double total = 0.0;
  for (size_t i = 1; i < count; ++i) {
    const double chord = datamunge_cad_Vec3d_length(
        datamunge_cad_Vec3d_subtract(sample_at(points, i), sample_at(points, i - 1)));
    const double step             = kind == DATAMUNGE_CAD_NURBS_CENTRIPETAL ? sqrt(chord) : chord;
    *datamunge_vec_f64_at(out, i) = step;
    total += step;
  }
  if (total <= 0.0) {
    linear_parameters(out);
    return DATAMUNGE_OK;
  }
  double accumulated = 0.0;
  for (size_t i = 1; i + 1 < count; ++i) {
    double* value = datamunge_vec_f64_at(out, i);
    accumulated += *value;
    *value = accumulated / total;
  }
  *datamunge_vec_f64_at(out, count - 1) = 1.0;
  return DATAMUNGE_OK;
}

/** @brief Index of an in-band element in packed collocation storage. */
static size_t band_index(int row, int col, int degree) {
  return (size_t)row * (2 * (size_t)degree + 1) + (size_t)(col - row + degree);
}

/** @brief Solves the collocation system using only its nonzero band. */
static int solve_banded(double* a, int n, int degree, datamunge_cad_Vec4d* rhs) {
  for (int k = 0; k < n; ++k) {
    const double pivot = a[band_index(k, k, degree)];
    if (fabs(pivot) < 1e-300)
      return 0;
    const int last = min_index(n - 1, k + degree);
    for (int i = k + 1; i <= last; ++i) {
      const double factor = a[band_index(i, k, degree)] / pivot;
      if (factor == 0.0)
        continue;
      for (int j = k; j <= last; ++j)
        a[band_index(i, j, degree)] -= factor * a[band_index(k, j, degree)];
      rhs[i] = datamunge_cad_Vec4d_subtract(rhs[i], datamunge_cad_Vec4d_scale(rhs[k], factor));
    }
  }
  for (int i = n; i-- > 0;) {
    datamunge_cad_Vec4d sum  = rhs[i];
    const int           last = min_index(n - 1, i + degree);
    for (int j = i + 1; j <= last; ++j)
      sum = datamunge_cad_Vec4d_subtract(
          sum, datamunge_cad_Vec4d_scale(rhs[j], a[band_index(i, j, degree)]));
    rhs[i] = datamunge_cad_Vec4d_divide(sum, a[band_index(i, i, degree)]);
  }
  return 1;
}

/** @brief Sets end knots and leaves the allocated interior for the fitting rule. */
static void fit_end_knots(datamunge_cad_NurbsEdit* work, int degree) {
  for (int i = 0; i <= degree; ++i)
    work->knots[work->control_count + (size_t)i] = 1.0;
}

datamunge_status datamunge_cad_nurbs_interpolate_homogeneous(
    datamunge_cad_NurbsControl points,
    int                        degree,
    datamunge_cvec_f64         parameters,
    datamunge_cad_NurbsEdit*   out) {
  if (!out || !points.data || !parameters.data || degree < 1 || points.count <= (size_t)degree ||
      points.count != parameters.size || points.count >= INT_MAX - (size_t)degree)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS interpolation views");
  const size_t n = points.count, width = (size_t)degree + 1, bands = 2 * (size_t)degree + 1;
  if (n > SIZE_MAX / sizeof(double) / bands)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NURBS collocation band is too large");

  datamunge_cad_NurbsEdit work;
  DATAMUNGE_TRY(allocate_edit(n + width, n, &work));
  double           local[48], *basis = NULL;
  double*          matrix = NULL;
  datamunge_status status = scratch_doubles(3, width, local, 48, &basis);
  if (status != DATAMUNGE_OK)
    goto done;
  matrix = datamunge_calloc(n * bands, sizeof(*matrix));
  if (!matrix) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate NURBS collocation band");
    goto done;
  }
  fit_end_knots(&work, degree);
  for (size_t j = 1; j < n - (size_t)degree; ++j) {
    double sum = 0.0;
    for (size_t i = j; i < j + (size_t)degree; ++i)
      sum += datamunge_cvec_f64_get(parameters, i);
    work.knots[j + (size_t)degree] = sum / (double)degree;
  }
  const datamunge_cvec_f64 knots = datamunge_cvec_f64_of(work.knots, work.knot_count);
  for (int i = 0; i < (int)n; ++i) {
    const double value = datamunge_cvec_f64_get(parameters, (size_t)i);
    const int    span  = find_span(degree, knots, value, (int)n);
    if (span < 0) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS interpolation span");
      goto done;
    }
    basis_values(span, value, degree, knots, basis, basis + width, basis + 2 * width);
    for (int j = 0; j <= degree; ++j) {
      const int column = span - degree + j;
      if (column - i <= degree && i - column <= degree)
        matrix[band_index(i, column, degree)] = basis[j];
    }
    work.control[i] = control_at(points, (size_t)i);
  }
  if (!solve_banded(matrix, (int)n, degree, work.control)) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "singular NURBS collocation matrix");
    goto done;
  }
  *out = work;

done:
  if (basis != local)
    datamunge_free(basis);
  datamunge_free(matrix);
  if (status != DATAMUNGE_OK)
    datamunge_cad_nurbs_edit_free(&work);
  return status;
}

datamunge_status datamunge_cad_nurbs_interpolate_curve(
    const void*              points,
    int                      degree,
    datamunge_cvec_f64       parameters,
    datamunge_cad_NurbsEdit* out) {
  const size_t count = parameters.size;
  if (!points || !out || !parameters.data || degree < 1 || count <= (size_t)degree ||
      count >= INT_MAX - (size_t)degree)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS interpolation samples");
  if (count > SIZE_MAX / sizeof(datamunge_cad_Vec4d))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NURBS sample array is too large");
  datamunge_cad_Vec4d local[32], *weighted = scratch_controls(count, local, 32);
  if (!weighted)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate NURBS interpolation samples");
  for (size_t i = 0; i < count; ++i)
    weighted[i] = datamunge_cad_Vec4d_from_weighted(sample_at(points, i), 1.0);
  const datamunge_status status = datamunge_cad_nurbs_interpolate_homogeneous(
      (datamunge_cad_NurbsControl){weighted, count}, degree, parameters, out);
  if (weighted != local)
    datamunge_free(weighted);
  return status;
}

/** @brief Places approximation knots using the sample distribution. */
static void approximation_knots(
    datamunge_cad_NurbsEdit* work,
    int                      degree,
    const double*            parameters,
    int                      count) {
  fit_end_knots(work, degree);
  const int    interior = (int)work->control_count - degree - 1;
  const double step     = (double)count / (double)(interior + 1);
  for (int j = 1; j <= interior; ++j) {
    const double at         = (double)j * step;
    const int    i          = (int)at;
    const double alpha      = at - (double)i;
    const int    lo         = max_zero(min_index(count - 1, i - 1));
    const int    hi         = max_zero(min_index(count - 1, i));
    work->knots[j + degree] = (1.0 - alpha) * parameters[lo] + alpha * parameters[hi];
  }
}

/** @brief Builds and solves the endpoint-constrained design matrix in each Cartesian coordinate. */
static datamunge_status fit_interior(
    const void*              points,
    const double*            parameters,
    int                      count,
    int                      degree,
    double*                  basis,
    datamunge_cad_NurbsEdit* work,
    int*                     fitted) {
  const size_t rows = (size_t)count - 2, unknowns = work->control_count - 2;
  const size_t width = (size_t)degree + 1;
  if (rows > SIZE_MAX / sizeof(double) / unknowns)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NURBS design matrix is too large");
  double rhs_local[192], *rhs;
  DATAMUNGE_TRY(scratch_doubles(3, rows + unknowns, rhs_local, 192, &rhs));
  double*          matrix = datamunge_calloc(rows * unknowns, sizeof(*matrix));
  datamunge_status status = DATAMUNGE_OK;
  if (!matrix) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate NURBS design matrix");
    goto done;
  }
  const datamunge_cvec_f64  knots = datamunge_cvec_f64_of(work->knots, work->knot_count);
  const datamunge_cad_Vec3d first = sample_at(points, 0),
                            last  = sample_at(points, (size_t)count - 1);
  for (size_t i = 0; i < rows; ++i) {
    const double u    = parameters[i + 1];
    const int    span = find_span(degree, knots, u, (int)work->control_count);
    if (span < 0) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS approximation span");
      goto done;
    }
    basis_values(span, u, degree, knots, basis, basis + width, basis + 2 * width);
    double n0 = 0.0, nn = 0.0;
    for (int j = 0; j <= degree; ++j) {
      const size_t column = (size_t)(span - degree + j);
      if (column == 0)
        n0 = basis[j];
      else if (column == unknowns + 1)
        nn = basis[j];
      else
        matrix[i * unknowns + column - 1] = basis[j];
    }
    const datamunge_cad_Vec3d target = datamunge_cad_Vec3d_subtract(
        datamunge_cad_Vec3d_subtract(
            sample_at(points, i + 1), datamunge_cad_Vec3d_scale(first, n0)),
        datamunge_cad_Vec3d_scale(last, nn));
    rhs[i]            = target.x;
    rhs[rows + i]     = target.y;
    rhs[2 * rows + i] = target.z;
  }

  double* solution = rhs + 3 * rows;
  for (size_t c = 0; c < 3; ++c) {
    status = datamunge_cad_matrix_solve_least_squares(
        datamunge_cmat_f64_of(matrix, rows, unknowns),
        datamunge_cvec_f64_of(rhs + c * rows, rows),
        datamunge_vec_f64_of(solution + c * unknowns, unknowns),
        1e-14,
        fitted);
    if (status != DATAMUNGE_OK || !*fitted)
      goto done;
  }
  for (size_t j = 0; j < unknowns; ++j) {
    const datamunge_cad_Vec3d value = {
        solution[j], solution[unknowns + j], solution[2 * unknowns + j]};
    work->control[j + 1] = datamunge_cad_Vec4d_from_weighted(value, 1.0);
  }

done:
  datamunge_free(matrix);
  if (rhs != rhs_local)
    datamunge_free(rhs);
  return status;
}

datamunge_status datamunge_cad_nurbs_approximate_curve(
    const void*                         points,
    size_t                              count,
    int                                 degree,
    int                                 control_count,
    datamunge_cad_NurbsParameterization kind,
    int*                                fitted,
    datamunge_cad_NurbsEdit*            out) {
  if (!out || !fitted || !points || degree < 1 || control_count <= degree ||
      count < (size_t)control_count || count >= INT_MAX - (size_t)degree ||
      count > SIZE_MAX / sizeof(datamunge_cad_Vec3d))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS approximation samples");
  const size_t width = (size_t)degree + 1;
  double       stack[96], *parameters;
  DATAMUNGE_TRY(scratch_doubles(count + 3 * width, 1, stack, 96, &parameters));
  datamunge_cad_NurbsEdit work = {0};
  datamunge_status        status =
      allocate_edit((size_t)control_count + width, (size_t)control_count, &work);
  if (status != DATAMUNGE_OK)
    goto done;
  status = datamunge_cad_nurbs_parameters(points, kind, datamunge_vec_f64_of(parameters, count));
  if (status != DATAMUNGE_OK)
    goto done;
  approximation_knots(&work, degree, parameters, (int)count);
  for (int i = 0; i < control_count; ++i)
    work.control[i].w = 1.0;
  work.control[0] = datamunge_cad_Vec4d_from_weighted(sample_at(points, 0), 1.0);
  work.control[control_count - 1] =
      datamunge_cad_Vec4d_from_weighted(sample_at(points, count - 1), 1.0);
  int solved = 1;
  if (control_count > 2)
    status =
        fit_interior(points, parameters, (int)count, degree, parameters + count, &work, &solved);
  if (status == DATAMUNGE_OK) {
    if (!solved) {
      datamunge_free(work.knots);
      work.knots      = NULL;
      work.knot_count = 0;
    }
    *fitted = solved;
    *out    = work;
  }

done:
  if (parameters != stack)
    datamunge_free(parameters);
  if (status != DATAMUNGE_OK)
    datamunge_cad_nurbs_edit_free(&work);
  return status;
}
