/** @file bspline.c
 *  @brief B-spline knot checks, span search and Cox-de Boor local evaluation (C port of
 *         bspline.cpp). */
#include <datamunge/base/alloc.h>
#include <datamunge/fda/bspline.h>

#include <stdint.h>
#include <string.h>

datamunge_status datamunge_fda_bspline_basis_check(size_t degree, const double* knots, size_t n, size_t* basis_size) {
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BSplineBasis: knot vector must not be empty");
  /* degree >= n guards the wrapped 2 * (degree + 1) of huge degrees (undefined indexing before). */
  if (n < 2 * (degree + 1) || degree >= n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BSplineBasis: knot vector is too short for the degree");
  for (size_t i = 1; i < n; ++i)
    if (knots[i] < knots[i - 1])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BSplineBasis: knot vector must be nondecreasing");
  const size_t size = n - degree - 1;
  if (size == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BSplineBasis: basis size must be positive");
  if (knots[degree] >= knots[size])
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BSplineBasis: support interval must have positive width");
  *basis_size = size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_bspline_open_uniform_knots(size_t degree, size_t basis_size, double min_x, double max_x,
                                                          double** out, size_t* knot_count) {
  if (basis_size == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BSplineBasis::open_uniform: basis size must be positive");
  if (basis_size < degree + 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "BSplineBasis::open_uniform: basis size must be at least degree + 1");
  if (!(min_x < max_x))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BSplineBasis::open_uniform: require min_x < max_x");
  const size_t n = basis_size + degree + 1;
  if (n < basis_size || n > SIZE_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "BSplineBasis::open_uniform: out of memory");
  double* knots = (double*)datamunge_alloc(n * sizeof(double));
  if (!knots) return datamunge_error(DATAMUNGE_NO_MEMORY, "BSplineBasis::open_uniform: out of memory");
  size_t k = 0;
  for (size_t i = 0; i <= degree; ++i) knots[k++] = min_x;
  const size_t interior_count = basis_size - degree - 1;
  for (size_t j = 1; j <= interior_count; ++j)
    knots[k++] = min_x + (max_x - min_x) * (double)j / (double)(interior_count + 1);
  for (size_t i = 0; i <= degree; ++i) knots[k++] = max_x;
  *out = knots;
  *knot_count = n;
  return DATAMUNGE_OK;
}

size_t datamunge_fda_bspline_basis_find_span(const datamunge_fda_BSplineBasisView* b, double x) {
  const size_t n = b->basis_size - 1;
  if (x >= b->knots[b->basis_size]) return n;
  size_t low = b->degree, high = b->basis_size, mid = (low + high) / 2;
  while (x < b->knots[mid] || x >= b->knots[mid + 1]) {
    if (x < b->knots[mid])
      high = mid;
    else
      low = mid;
    mid = (low + high) / 2;
  }
  return mid;
}

datamunge_status datamunge_fda_bspline_basis_evaluate_point(const datamunge_fda_BSplineBasisView* b, double x,
                                                            size_t* indices, double* values, size_t* count) {
  const size_t p = b->degree;
  const double xmin = b->knots[p], xmax = b->knots[b->basis_size];
  *count = 0;
  if (x < xmin || x > xmax) return DATAMUNGE_OK;
  const size_t span = datamunge_fda_bspline_basis_find_span(b, x);
  double stack[3 * 16];
  double* scratch = stack;
  if (p + 1 > 16) {
    if (p + 1 > SIZE_MAX / (3 * sizeof(double))) return datamunge_error(DATAMUNGE_NO_MEMORY, "BSplineBasis: out of memory");
    scratch = (double*)datamunge_alloc(3 * (p + 1) * sizeof(double));
    if (!scratch) return datamunge_error(DATAMUNGE_NO_MEMORY, "BSplineBasis: out of memory");
  }
  double *left = scratch, *right = scratch + (p + 1), *basis = scratch + 2 * (p + 1);
  for (size_t i = 0; i <= p; ++i) left[i] = right[i] = basis[i] = 0.0;
  basis[0] = 1.0;
  const double* knots = b->knots;
  for (size_t j = 1; j <= p; ++j) {
    left[j] = x - knots[span + 1 - j];
    right[j] = knots[span + j] - x;
    double saved = 0.0;
    for (size_t r = 0; r < j; ++r) {
      const double denom = right[r + 1] + left[j - r];
      const double temp = (denom == 0.0) ? 0.0 : basis[r] / denom;
      basis[r] = saved + right[r + 1] * temp;
      saved = left[j - r] * temp;
    }
    basis[j] = saved;
  }
  const size_t first = span - p;
  size_t c = 0;
  for (size_t local = 0; local <= p; ++local) {
    const double value = basis[local];
    if (value == 0.0) continue;
    indices[c] = first + local;
    values[c] = value;
    ++c;
  }
  *count = c;
  if (scratch != stack) datamunge_free(scratch);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_bspline_strides(const size_t* basis_sizes, size_t dims, size_t* strides, size_t* total) {
  if (!dims) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BSpline: at least one basis is required");
  size_t size = 1;
  for (size_t i = dims; i-- > 0;) {
    strides[i] = size;
    if (basis_sizes[i] > SIZE_MAX / size)
      return datamunge_error(DATAMUNGE_OVERFLOW, "BSpline: tensor-product basis is too large");
    size *= basis_sizes[i];
  }
  *total = size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_bspline_evaluate_point(const datamunge_fda_BSplineBasisView* bases,
                                                      const size_t* strides, size_t dims, const double* point,
                                                      size_t point_dim, size_t** out_indices, double** out_values,
                                                      size_t* out_count) {
  if (point_dim != dims)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "BSpline::evaluate_point: point dimension does not match basis dimension");
  /* Capacity: product of (degree + 1) over the dimensions. */
  size_t cap = 1, max_local = 1;
  for (size_t d = 0; d < dims; ++d) {
    const size_t l = bases[d].degree + 1;
    if (l == 0 || cap > SIZE_MAX / l) return datamunge_error(DATAMUNGE_NO_MEMORY, "BSpline: out of memory");
    cap *= l;
    if (l > max_local) max_local = l;
  }
  if (cap > SIZE_MAX / (2 * sizeof(double)) || max_local > SIZE_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "BSpline: out of memory");
  size_t* idx = (size_t*)datamunge_alloc(2 * cap * sizeof(size_t));
  double* val = (double*)datamunge_alloc(2 * cap * sizeof(double));
  size_t* lidx = (size_t*)datamunge_alloc(max_local * sizeof(size_t));
  double* lval = (double*)datamunge_alloc(max_local * sizeof(double));
  datamunge_status s = DATAMUNGE_OK;
  if (!idx || !val || !lidx || !lval) {
    s = datamunge_error(DATAMUNGE_NO_MEMORY, "BSpline: out of memory");
    goto fail;
  }
  /* Ping-pong halves: current terms at cur, next at nxt. */
  size_t *cur_i = idx, *nxt_i = idx + cap;
  double *cur_v = val, *nxt_v = val + cap;
  size_t n = 1;
  cur_i[0] = 0;
  cur_v[0] = 1.0;
  for (size_t d = 0; d < dims; ++d) {
    size_t ln = 0;
    if ((s = datamunge_fda_bspline_basis_evaluate_point(&bases[d], point[d], lidx, lval, &ln)) != DATAMUNGE_OK)
      goto fail;
    if (!ln) {
      n = 0;
      break;
    }
    size_t m = 0;
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < ln; ++j) {
        nxt_i[m] = cur_i[i] + lidx[j] * strides[d];
        nxt_v[m] = cur_v[i] * lval[j];
        ++m;
      }
    size_t* ti = cur_i;
    cur_i = nxt_i;
    nxt_i = ti;
    double* tv = cur_v;
    cur_v = nxt_v;
    nxt_v = tv;
    n = m;
  }
  datamunge_free(lidx);
  datamunge_free(lval);
  if (!n) {
    datamunge_free(idx);
    datamunge_free(val);
    *out_indices = NULL;
    *out_values = NULL;
    *out_count = 0;
    return DATAMUNGE_OK;
  }
  if (cur_i != idx) {
    memmove(idx, cur_i, n * sizeof(size_t));
    memmove(val, cur_v, n * sizeof(double));
  }
  *out_indices = idx;
  *out_values = val;
  *out_count = n;
  return DATAMUNGE_OK;
fail:
  datamunge_free(idx);
  datamunge_free(val);
  datamunge_free(lidx);
  datamunge_free(lval);
  return s;
}
