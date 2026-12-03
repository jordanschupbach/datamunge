/** @file cubic_spline.c
 *  @brief Validated natural-moment solve, local-power derivatives and sampled diagnostics (see cubic_spline.h). */
#include <datamunge/algorithms/cubic_spline.h>
#include <datamunge/base/alloc.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Stores @p value when it fits finite double storage. */
static datamunge_status spline_finite(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "cubic spline: nonfinite or unrepresentable arithmetic");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/** @brief Requires every value to be finite. */
static datamunge_status spline_finite_array(const double* values, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(values[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cubic spline: nonfinite input");
  return DATAMUNGE_OK;
}

/** @brief Requires finite strictly increasing knots. */
static datamunge_status spline_knots(const double* xs, size_t n) {
  DATAMUNGE_TRY(spline_finite_array(xs, n));
  for (size_t i = 1; i < n; ++i)
    if (!(xs[i] > xs[i - 1])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cubic spline: knots must increase");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cubic_spline_validate(const datamunge_algorithms_CubicSpline* s) {
  DATAMUNGE_TRY(spline_knots(s->xs, s->xs_size));
  const size_t n = s->xs_size, count = n >= 2 ? n - 1 : 0;
  if (s->a_size != (n == 1 ? 1 : count) || s->b_size != count || s->c_size != count || s->d_size != count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cubic spline: malformed coefficient arrays");
  DATAMUNGE_TRY(spline_finite_array(s->a, s->a_size));
  DATAMUNGE_TRY(spline_finite_array(s->b, s->b_size));
  DATAMUNGE_TRY(spline_finite_array(s->c, s->c_size));
  DATAMUNGE_TRY(spline_finite_array(s->d, s->d_size));
  return DATAMUNGE_OK;
}

/** @brief Requires an order in [0, 3]. */
static datamunge_status spline_order(unsigned order) {
  if (order > 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cubic spline: derivative order outside [0,3]");
  return DATAMUNGE_OK;
}

/** @brief Evaluates a validated model at a finite query. */
static datamunge_status spline_evaluate(const datamunge_algorithms_CubicSpline* s, double x, unsigned order, double* out) {
  const size_t n = s->xs_size;
  if (n == 0) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  if (n == 1) {
    *out = order ? 0 : s->a[0];
    return DATAMUNGE_OK;
  }
  /* upper_bound: first knot greater than x. */
  size_t lo = 0, len = n;
  while (len > 0) {
    const size_t half = len / 2;
    if (!(x < s->xs[lo + half])) {
      lo += half + 1;
      len -= half + 1;
    } else {
      len = half;
    }
  }
  const size_t position = lo;
  const size_t i = position == 0 ? 0 : (n - 2 < position - 1 ? n - 2 : position - 1);
  if (order == 3) {
    const double v = 6. * s->d[i];
    return spline_finite(v, out);
  }
  double t = 0;
  {
    const double v = x - s->xs[i];
    DATAMUNGE_TRY(spline_finite(v, &t));
  }
  double v;
  if (order == 2)
    v = 2. * s->c[i] + 6. * t * s->d[i];
  else if (order == 1)
    v = s->b[i] + t * (2. * s->c[i] + 3. * t * s->d[i]);
  else
    v = s->a[i] + t * (s->b[i] + t * (s->c[i] + t * s->d[i]));
  return spline_finite(v, out);
}

/** @brief Allocates @p n doubles; *ok is cleared on failure (n == 0 yields NULL). */
static double* spline_alloc(size_t n, int* ok) {
  if (n == 0) return NULL;
  double* p = n > SIZE_MAX / sizeof(double) ? NULL : datamunge_alloc(n * sizeof(double));
  if (!p) *ok = 0;
  return p;
}

/** @brief Duplicates @p n doubles. */
static double* spline_dup(const double* v, size_t n, int* ok) {
  double* p = spline_alloc(n, ok);
  if (p) memcpy(p, v, n * sizeof(double));
  return p;
}

/** @brief Working arrays of a fit. */
typedef struct spline_work {
  double *h, *secants, *moments, *lower, *diag, *upper, *rhs;
} spline_work;

/** @brief The canonical natural moment solve. */
static datamunge_status spline_fit_kernel(const double* xs, size_t xs_size, const double* ys, size_t ys_size,
                                          datamunge_algorithms_NaturalCubicSplineTrace* trace, size_t max_knots,
                                          datamunge_algorithms_CubicSpline* s, spline_work* w) {
  if (xs_size != ys_size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cubic spline: mismatched data lengths");
  DATAMUNGE_TRY(spline_knots(xs, xs_size));
  DATAMUNGE_TRY(spline_finite_array(ys, ys_size));
  const size_t n = xs_size;
  if (max_knots && n > max_knots) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cubic spline: complete knot cap exceeded");
  int ok = 1;
  s->xs = spline_dup(xs, n, &ok);
  s->xs_size = n;
  if (!ok) return DATAMUNGE_NO_MEMORY;
  if (n < 2) {
    s->a = spline_dup(ys, n, &ok);
    s->a_size = n;
    if (trace) {
      trace->moments = spline_alloc(n, &ok);
      if (trace->moments) trace->moments[0] = 0;
    }
    return ok ? DATAMUNGE_OK : DATAMUNGE_NO_MEMORY;
  }
  w->h = spline_alloc(n - 1, &ok);
  w->secants = spline_alloc(n - 1, &ok);
  w->moments = spline_alloc(n, &ok);
  if (!ok) return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < n; ++i) w->moments[i] = 0;
  double* h = w->h;
  double* secants = w->secants;
  double* moments = w->moments;
  for (size_t i = 0; i + 1 < n; ++i) {
    const double width = xs[i + 1] - xs[i];
    DATAMUNGE_TRY(spline_finite(width, &h[i]));
    DATAMUNGE_TRY(spline_finite(((long double)ys[i + 1] - ys[i]) / h[i], &secants[i]));
  }
  if (trace) {
    trace->interval_count = n - 1;
    trace->widths = spline_dup(h, n - 1, &ok);
    trace->secants = spline_dup(secants, n - 1, &ok);
    if (!ok) return DATAMUNGE_NO_MEMORY;
  }
  if (n >= 3) {
    const size_t k = n - 2;
    w->lower = spline_alloc(k, &ok);
    w->diag = spline_alloc(k, &ok);
    w->upper = spline_alloc(k, &ok);
    w->rhs = spline_alloc(k, &ok);
    if (!ok) return DATAMUNGE_NO_MEMORY;
    double *lower = w->lower, *diag = w->diag, *upper = w->upper, *rhs = w->rhs;
    for (size_t i = 0; i < k; ++i) {
      lower[i] = i ? h[i] : 0;
      DATAMUNGE_TRY(spline_finite(2.L * ((long double)h[i] + h[i + 1]), &diag[i]));
      upper[i] = i + 1 < k ? h[i + 1] : 0;
      DATAMUNGE_TRY(spline_finite(6.L * ((long double)secants[i + 1] - secants[i]), &rhs[i]));
    }
    if (trace) {
      trace->system_size = k;
      trace->lower = spline_dup(lower, k, &ok);
      trace->diagonal = spline_dup(diag, k, &ok);
      trace->upper = spline_dup(upper, k, &ok);
      trace->rhs = spline_dup(rhs, k, &ok);
      trace->multipliers = spline_alloc(k, &ok);
      if (!ok) return DATAMUNGE_NO_MEMORY;
      for (size_t i = 0; i < k; ++i) trace->multipliers[i] = 0;
    }
    for (size_t i = 1; i < k; ++i) {
      double multiplier = 0;
      {
        const double v = lower[i] / diag[i - 1];
        DATAMUNGE_TRY(spline_finite(v, &multiplier));
      }
      {
        const double v = diag[i] - multiplier * upper[i - 1];
        DATAMUNGE_TRY(spline_finite(v, &diag[i]));
      }
      {
        const double v = rhs[i] - multiplier * rhs[i - 1];
        DATAMUNGE_TRY(spline_finite(v, &rhs[i]));
      }
      if (diag[i] <= 0) return datamunge_error(DATAMUNGE_OVERFLOW, "cubic spline: nonpositive Thomas pivot");
      if (trace) {
        trace->multipliers[i] = multiplier;
        ++trace->eliminations;
      }
    }
    {
      const double v = rhs[k - 1] / diag[k - 1];
      DATAMUNGE_TRY(spline_finite(v, &moments[n - 2]));
    }
    for (size_t i = k - 1; i-- > 0;) {
      const double v = (rhs[i] - upper[i] * moments[i + 2]) / diag[i];
      DATAMUNGE_TRY(spline_finite(v, &moments[i + 1]));
    }
    if (trace) {
      trace->pivots = spline_dup(diag, k, &ok);
      trace->reduced_rhs = spline_dup(rhs, k, &ok);
      if (!ok) return DATAMUNGE_NO_MEMORY;
      trace->back_substitutions = k;
    }
  }
  s->a = spline_alloc(n - 1, &ok);
  s->b = spline_alloc(n - 1, &ok);
  s->c = spline_alloc(n - 1, &ok);
  s->d = spline_alloc(n - 1, &ok);
  if (!ok) return DATAMUNGE_NO_MEMORY;
  s->a_size = s->b_size = s->c_size = s->d_size = n - 1;
  for (size_t i = 0; i < n - 1; ++i) s->a[i] = s->b[i] = s->c[i] = s->d[i] = 0;
  for (size_t i = 0; i + 1 < n; ++i) {
    s->a[i] = ys[i];
    DATAMUNGE_TRY(spline_finite((long double)secants[i] - (long double)h[i] * (2.L * moments[i] + moments[i + 1]) / 6,
                                &s->b[i]));
    s->c[i] = moments[i] / 2;
    DATAMUNGE_TRY(spline_finite(((long double)moments[i + 1] - moments[i]) / (6.L * h[i]), &s->d[i]));
    if (trace) ++trace->coefficient_intervals;
  }
  if (trace) {
    trace->moments = spline_dup(moments, n, &ok);
    if (!ok) return DATAMUNGE_NO_MEMORY;
  }
  return DATAMUNGE_OK;
}

/** @brief Releases working arrays. */
static void spline_work_free(spline_work* w) {
  datamunge_free(w->h);
  datamunge_free(w->secants);
  datamunge_free(w->moments);
  datamunge_free(w->lower);
  datamunge_free(w->diag);
  datamunge_free(w->upper);
  datamunge_free(w->rhs);
}

datamunge_status datamunge_algorithms_natural_cubic_spline(const double* xs, size_t xs_size, const double* ys,
                                                           size_t ys_size, datamunge_algorithms_CubicSpline* out) {
  memset(out, 0, sizeof *out);
  spline_work w = {0};
  datamunge_status s = spline_fit_kernel(xs, xs_size, ys, ys_size, NULL, 0, out, &w);
  spline_work_free(&w);
  if (s != DATAMUNGE_OK) datamunge_algorithms_CubicSpline_free(out);
  return s;
}

datamunge_status datamunge_algorithms_natural_cubic_spline_trace(const double* xs, size_t xs_size, const double* ys,
                                                                 size_t ys_size, size_t max_knots,
                                                                 datamunge_algorithms_NaturalCubicSplineTrace* out) {
  memset(out, 0, sizeof *out);
  spline_work w = {0};
  datamunge_status s = spline_fit_kernel(xs, xs_size, ys, ys_size, out, max_knots, &out->spline, &w);
  spline_work_free(&w);
  if (s != DATAMUNGE_OK) datamunge_algorithms_NaturalCubicSplineTrace_free(out);
  return s;
}

void datamunge_algorithms_CubicSpline_free(datamunge_algorithms_CubicSpline* spline) {
  if (!spline) return;
  datamunge_free(spline->xs);
  datamunge_free(spline->a);
  datamunge_free(spline->b);
  datamunge_free(spline->c);
  datamunge_free(spline->d);
  memset(spline, 0, sizeof *spline);
}

void datamunge_algorithms_NaturalCubicSplineTrace_free(datamunge_algorithms_NaturalCubicSplineTrace* t) {
  if (!t) return;
  datamunge_algorithms_CubicSpline_free(&t->spline);
  datamunge_free(t->widths);
  datamunge_free(t->secants);
  datamunge_free(t->moments);
  datamunge_free(t->lower);
  datamunge_free(t->diagonal);
  datamunge_free(t->upper);
  datamunge_free(t->rhs);
  datamunge_free(t->multipliers);
  datamunge_free(t->pivots);
  datamunge_free(t->reduced_rhs);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_cubic_spline_eval(const datamunge_algorithms_CubicSpline* spline, double x,
                                                        double* out) {
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cubic spline: nonfinite query");
  DATAMUNGE_TRY(datamunge_algorithms_cubic_spline_validate(spline));
  return spline_evaluate(spline, x, 0, out);
}

datamunge_status datamunge_algorithms_cubic_spline_evaluate(const datamunge_algorithms_CubicSpline* spline, double x,
                                                            unsigned derivative, double* out) {
  DATAMUNGE_TRY(spline_order(derivative));
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cubic spline: nonfinite query");
  return spline_evaluate(spline, x, derivative, out);
}

datamunge_status datamunge_algorithms_cubic_spline_evaluate_many(const datamunge_algorithms_CubicSpline* spline,
                                                                 const double* queries, size_t count,
                                                                 unsigned derivative, double* out) {
  DATAMUNGE_TRY(spline_order(derivative));
  DATAMUNGE_TRY(spline_finite_array(queries, count));
  for (size_t i = 0; i < count; ++i) DATAMUNGE_TRY(spline_evaluate(spline, queries[i], derivative, &out[i]));
  return DATAMUNGE_OK;
}

/** @brief Runs the census into @p r (arrays already allocated). */
static datamunge_status scan_kernel(datamunge_algorithms_spline_function_fn model, void* model_user,
                                    datamunge_algorithms_spline_function_fn reference, void* reference_user,
                                    const double* queries, size_t count, datamunge_algorithms_InterpolationErrorScan* r) {
  for (size_t i = 0; i < count; ++i) {
    const double x = queries[i];
    double predicted = 0, expected = 0;
    DATAMUNGE_TRY(model(model_user, x, &predicted));
    DATAMUNGE_TRY(reference(reference_user, x, &expected));
    if (!isfinite(predicted) || !isfinite(expected))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "interpolation error: nonfinite callback value");
    double error = 0;
    DATAMUNGE_TRY(spline_finite(fabsl((long double)predicted - expected), &error));
    r->predictions[i] = predicted;
    r->references[i] = expected;
    r->absolute_errors[i] = error;
    if (error > r->max_abs_error) {
      r->max_abs_error = error;
      r->worst_index = i;
    }
  }
  if (r->max_abs_error > 0) {
    long double sum = 0;
    for (size_t i = 0; i < count; ++i) {
      const long double z = (long double)r->absolute_errors[i] / r->max_abs_error;
      sum += z * z;
    }
    DATAMUNGE_TRY(spline_finite((long double)r->max_abs_error * sqrtl(sum / count), &r->rms_error));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_interpolation_error_scan(datamunge_algorithms_spline_function_fn model,
                                                               void* model_user,
                                                               datamunge_algorithms_spline_function_fn reference,
                                                               void* reference_user, const double* queries,
                                                               size_t count, size_t max_queries,
                                                               datamunge_algorithms_InterpolationErrorScan* out) {
  memset(out, 0, sizeof *out);
  if (!model || !reference) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "interpolation error: empty callback");
  DATAMUNGE_TRY(spline_finite_array(queries, count));
  if (max_queries && count > max_queries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "interpolation error: complete query cap exceeded");
  int ok = 1;
  out->queries = spline_dup(queries, count, &ok);
  out->predictions = spline_alloc(count, &ok);
  out->references = spline_alloc(count, &ok);
  out->absolute_errors = spline_alloc(count, &ok);
  datamunge_status s = DATAMUNGE_NO_MEMORY;
  if (ok) {
    out->size = count;
    out->has_samples = count != 0;
    s = scan_kernel(model, model_user, reference, reference_user, queries, count, out);
  }
  if (s != DATAMUNGE_OK) datamunge_algorithms_InterpolationErrorScan_free(out);
  return s;
}

void datamunge_algorithms_InterpolationErrorScan_free(datamunge_algorithms_InterpolationErrorScan* scan) {
  if (!scan) return;
  datamunge_free(scan->queries);
  datamunge_free(scan->predictions);
  datamunge_free(scan->references);
  datamunge_free(scan->absolute_errors);
  memset(scan, 0, sizeof *scan);
}
