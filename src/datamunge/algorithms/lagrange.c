/** @file lagrange.c
 *  @brief Checked direct Lagrange products with optional factor/term records (see lagrange.h). */
#include <datamunge/algorithms/lagrange.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Shape, finiteness and distinctness checks. */
static datamunge_status lagrange_validate(const double* xs, size_t nx, const double* ys, size_t ny, double x) {
  if (nx != ny || !isfinite(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lagrange shape/query");
  for (size_t j = 0; j < nx; ++j) {
    if (!isfinite(xs[j]) || !isfinite(ys[j])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lagrange finite data");
    for (size_t k = 0; k < j; ++k)
      if (xs[j] == xs[k]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lagrange duplicate node");
  }
  return DATAMUNGE_OK;
}

/** @brief Checked increment. */
static datamunge_status lagrange_inc(size_t* c) {
  if (*c == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Lagrange work overflow");
  ++*c;
  return DATAMUNGE_OK;
}

/** @brief Overflow status for a nonfinite intermediate. */
static datamunge_status lagrange_nonfinite(void) {
  return datamunge_error(DATAMUNGE_OVERFLOW, "Lagrange nonfinite intermediate");
}

/** @brief The shared producer; @p t (preallocated) records factors and terms when non-NULL. */
static datamunge_status lagrange_run(const double* xs, const double* ys, size_t n, double x,
                                     datamunge_algorithms_LagrangeTrace* t, datamunge_algorithms_LagrangeAnalysis* out) {
  memset(out, 0, sizeof *out);
  for (size_t j = 0; j < n; ++j) {
    double term = ys[j];
    for (size_t k = 0; k < n; ++k) {
      if (k == j) continue;
      const double numerator = x - xs[k], denominator = xs[j] - xs[k];
      const bool wide = !isfinite(numerator) || !isfinite(denominator);
      const double ratio = wide ? (double)(((long double)x - xs[k]) / ((long double)xs[j] - xs[k]))
                                : numerator / denominator;
      if (!isfinite(ratio)) return lagrange_nonfinite();
      DATAMUNGE_TRY(lagrange_inc(&out->work.ratio_evaluations));
      const double before = term;
      term = term * ratio;
      if (!isfinite(term)) return lagrange_nonfinite();
      DATAMUNGE_TRY(lagrange_inc(&out->work.term_multiplications));
      if (t) {
        const datamunge_algorithms_LagrangeFactor f = {j, k, ratio, before, term, wide};
        t->factors[t->factor_count++] = f;
      }
    }
    const double before = out->value;
    const double sum = out->value + term;
    if (!isfinite(sum)) return lagrange_nonfinite();
    out->value = sum;
    DATAMUNGE_TRY(lagrange_inc(&out->work.terms));
    DATAMUNGE_TRY(lagrange_inc(&out->work.sum_additions));
    if (t) {
      const datamunge_algorithms_LagrangeTerm tm = {j, term, before, out->value};
      t->terms[t->term_count++] = tm;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_lagrange_analyze(const double* xs, size_t nx, const double* ys, size_t ny,
                                                       double x, datamunge_algorithms_LagrangeAnalysis* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(lagrange_validate(xs, nx, ys, ny, x));
  return lagrange_run(xs, ys, nx, x, NULL, out);
}

datamunge_status datamunge_algorithms_lagrange_trace(const double* xs, size_t nx, const double* ys, size_t ny, double x,
                                                     size_t max_entries, datamunge_algorithms_LagrangeTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(lagrange_validate(xs, nx, ys, ny, x));
  const size_t n = nx;
  if (n > SIZE_MAX - 2 || (n && n > SIZE_MAX / (n + 2)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Lagrange capture count overflow");
  const size_t count = n * (n + 2);
  if (max_entries && count > max_entries) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Lagrange trace quota");
  const size_t nf = n ? n * (n - 1) : 0;
  if (nf > (size_t)PTRDIFF_MAX / sizeof *out->factors) return DATAMUNGE_NO_MEMORY;
  out->factors = datamunge_alloc(nf ? nf * sizeof *out->factors : 1);
  out->terms = datamunge_alloc(n ? n * sizeof *out->terms : 1);
  if (!out->factors || !out->terms) {
    datamunge_algorithms_LagrangeTrace_free(out);
    return DATAMUNGE_NO_MEMORY;
  }
  out->captured_entries = count;
  datamunge_algorithms_LagrangeAnalysis a;
  const datamunge_status st = lagrange_run(xs, ys, n, x, out, &a);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_LagrangeTrace_free(out);
    return st;
  }
  out->value = a.value;
  out->work = a.work;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_LagrangeTrace_free(datamunge_algorithms_LagrangeTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->factors);
  datamunge_free(trace->terms);
  memset(trace, 0, sizeof *trace);
}
