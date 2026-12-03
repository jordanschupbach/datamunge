/** @file power_iteration.c
 *  @brief Checked dense power iteration producer with optional step capture (see power_iteration.h). */
#include <datamunge/algorithms/power_iteration.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

/** @brief SplitMix64 step. */
static uint64_t pi_splitmix(uint64_t* s) {
  uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

/** @brief Rejects a nonfinite intermediate value. */
static datamunge_status pi_finite(double v, double* out) {
  if (!isfinite(v)) return datamunge_error(DATAMUNGE_OVERFLOW, "power iteration nonfinite arithmetic");
  *out = v;
  return DATAMUNGE_OK;
}

/** @brief Left-to-right dot product. */
static datamunge_status pi_dot(const double* a, const double* b, size_t n, double* out) {
  double sum = 0;
  for (size_t i = 0; i < n; ++i) DATAMUNGE_TRY(pi_finite(sum + a[i] * b[i], &sum));
  *out = sum;
  return DATAMUNGE_OK;
}

/** @brief One dense product into @p out with counted terms. */
static datamunge_status pi_matvec(const double* const* m, const double* v, size_t n, double* out,
                                  datamunge_algorithms_PowerIterationRun* r) {
  if (r->matvec_calls == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "power product count");
  ++r->matvec_calls;
  for (size_t i = 0; i < n; ++i) {
    out[i] = 0;
    for (size_t j = 0; j < n; ++j) {
      if (r->scalar_products == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "power scalar count");
      ++r->scalar_products;
      DATAMUNGE_TRY(pi_finite(out[i] + m[i][j] * v[j], &out[i]));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Admits retained entries. */
static datamunge_status pi_retain(size_t* used, size_t amount, size_t cap) {
  if (amount > SIZE_MAX - *used || (cap && (*used > cap || amount > cap - *used)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "power history cap");
  *used += amount;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_PowerIterationRun_free(datamunge_algorithms_PowerIterationRun* run) {
  if (!run) return;
  datamunge_free(run->vector);
  memset(run, 0, sizeof *run);
}

void datamunge_algorithms_PowerIterationTrace_free(datamunge_algorithms_PowerIterationTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_PowerIterationRun_free(&trace->run);
  datamunge_free(trace->initial);
  datamunge_free(trace->steps);
  datamunge_free(trace->step_vectors);
  memset(trace, 0, sizeof *trace);
}

/** @brief Grows the step arrays to hold one more step. */
static datamunge_status pi_reserve(datamunge_algorithms_PowerIterationTrace* t, size_t* cap, size_t n) {
  if (t->step_count < *cap) return DATAMUNGE_OK;
  const size_t grow = *cap ? *cap * 2 : 8;
  if (grow > SIZE_MAX / sizeof *t->steps || grow > SIZE_MAX / sizeof(double) / 3 / n)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "power iteration: out of memory");
  datamunge_algorithms_PowerIterationStep* s =
      (datamunge_algorithms_PowerIterationStep*)datamunge_realloc(t->steps, grow * sizeof *s);
  if (!s) return datamunge_error(DATAMUNGE_NO_MEMORY, "power iteration: out of memory");
  t->steps = s;
  double* v = (double*)datamunge_realloc(t->step_vectors, grow * 3 * n * sizeof(double));
  if (!v) return datamunge_error(DATAMUNGE_NO_MEMORY, "power iteration: out of memory");
  t->step_vectors = v;
  *cap = grow;
  return DATAMUNGE_OK;
}

/** @brief Validates and runs the seeded (start NULL) or explicit producer; @p t non-NULL captures. */
static datamunge_status pi_produce(const double* const* m, const size_t* widths, size_t n, const double* start,
                                   size_t start_size, int iterations, uint64_t seed,
                                   datamunge_algorithms_PowerIterationOptions options,
                                   datamunge_algorithms_PowerIterationRun* r,
                                   datamunge_algorithms_PowerIterationTrace* t) {
  if (iterations < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "power negative iterations");
  for (size_t i = 0; i < n; ++i) {
    if (widths[i] != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "power nonsquare");
    for (size_t j = 0; j < n; ++j)
      if (!isfinite(m[i][j])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "power nonfinite input");
  }
  if (start) {
    if (start_size != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "power initial shape");
    for (size_t i = 0; i < n; ++i)
      if (!isfinite(start[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "power initial finite");
  }
  if (options.max_iterations && (size_t)iterations > options.max_iterations)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "power iteration cap");
  if (!n) return DATAMUNGE_OK;
  if (n > SIZE_MAX / sizeof(double) / 3) return datamunge_error(DATAMUNGE_NO_MEMORY, "power iteration: out of memory");
  datamunge_status st = DATAMUNGE_OK;
  double* v = (double*)datamunge_alloc(n * sizeof(double));
  double* product = (double*)datamunge_alloc(n * sizeof(double));
  double* after = (double*)datamunge_alloc(n * sizeof(double));
  if (!v || !product || !after) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "power iteration: out of memory");
    goto done;
  }
  if (start) memcpy(v, start, n * sizeof(double));
  else
    for (size_t i = 0; i < n; ++i) v[i] = (double)(pi_splitmix(&seed) % 2000) / 1000. - 1.;
  double norm = 0;
  if ((st = pi_dot(v, v, n, &norm)) != DATAMUNGE_OK) goto done;
  norm = sqrt(norm);
  if (norm < 1e-18) {
    if (start) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "power zero initial vector");
      goto done;
    }
    memset(v, 0, n * sizeof(double));
    v[0] = 1;
    norm = 1;
  }
  for (size_t i = 0; i < n; ++i) v[i] /= norm;
  size_t entries = 0, cap = 0;
  if (t) {
    if ((st = pi_retain(&entries, n, options.max_trace_entries)) != DATAMUNGE_OK) goto done;
    t->initial = (double*)datamunge_alloc(n * sizeof(double));
    if (!t->initial) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "power iteration: out of memory");
      goto done;
    }
    memcpy(t->initial, v, n * sizeof(double));
  }
  for (int iteration = 0; iteration < iterations; ++iteration) {
    if (t) {
      if (n > (SIZE_MAX - 1) / 3) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "power history size");
        goto done;
      }
      if ((st = pi_retain(&entries, 3 * n + 1, options.max_trace_entries)) != DATAMUNGE_OK) goto done;
    }
    if ((st = pi_matvec(m, v, n, product, r)) != DATAMUNGE_OK) goto done;
    ++r->attempts;
    double pnorm = 0, ray = 0, residual = 0;
    if ((st = pi_dot(product, product, n, &pnorm)) != DATAMUNGE_OK) goto done;
    pnorm = sqrt(pnorm);
    if ((st = pi_dot(v, product, n, &ray)) != DATAMUNGE_OK) goto done;
    for (size_t i = 0; i < n; ++i) {
      double d = 0;
      if ((st = pi_finite(product[i] - ray * v[i], &d)) != DATAMUNGE_OK) goto done;
      if ((st = pi_finite(hypot(residual, d), &residual)) != DATAMUNGE_OK) goto done;
    }
    const bool accepted = pnorm >= 1e-18;
    bool flip = false;
    memcpy(after, accepted ? product : v, n * sizeof(double));
    if (accepted) {
      for (size_t i = 0; i < n; ++i) after[i] /= pnorm;
      double align = 0;
      if ((st = pi_dot(after, v, n, &align)) != DATAMUNGE_OK) goto done;
      flip = align < 0;
      if (flip)
        for (size_t i = 0; i < n; ++i) after[i] = -after[i];
      ++r->accepted;
    } else {
      r->tiny_product = true;
    }
    if (t) {
      if ((st = pi_reserve(t, &cap, n)) != DATAMUNGE_OK) goto done;
      double* base = t->step_vectors + t->step_count * 3 * n;
      memcpy(base, v, n * sizeof(double));
      memcpy(base + n, product, n * sizeof(double));
      memcpy(base + 2 * n, after, n * sizeof(double));
      const datamunge_algorithms_PowerIterationStep s = {(size_t)iteration, pnorm, ray, residual, flip, accepted};
      t->steps[t->step_count++] = s;
    }
    double* swap = v;
    v = after;
    after = swap;
    if (!accepted) break;
  }
  if ((st = pi_matvec(m, v, n, product, r)) != DATAMUNGE_OK) goto done;
  if ((st = pi_dot(v, product, n, &r->value)) != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < n; ++i) {
    double d = 0;
    if ((st = pi_finite(product[i] - r->value * v[i], &d)) != DATAMUNGE_OK) goto done;
    if ((st = pi_finite(hypot(r->residual_norm, d), &r->residual_norm)) != DATAMUNGE_OK) goto done;
  }
  r->vector = v;
  r->n = n;
  v = NULL;
done:
  datamunge_free(v);
  datamunge_free(product);
  datamunge_free(after);
  return st;
}

datamunge_status datamunge_algorithms_power_iteration_run(const double* const* rows, const size_t* widths, size_t n,
                                                          int iterations, uint64_t seed,
                                                          datamunge_algorithms_PowerIterationOptions options,
                                                          datamunge_algorithms_PowerIterationRun* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status st = pi_produce(rows, widths, n, NULL, 0, iterations, seed, options, out, NULL);
  if (st != DATAMUNGE_OK) datamunge_algorithms_PowerIterationRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_power_iteration_from(const double* const* rows, const size_t* widths, size_t n,
                                                           const double* start, size_t start_size, int iterations,
                                                           datamunge_algorithms_PowerIterationOptions options,
                                                           datamunge_algorithms_PowerIterationRun* out) {
  memset(out, 0, sizeof *out);
  static const double empty = 0.0;
  const datamunge_status st =
      pi_produce(rows, widths, n, start ? start : &empty, start_size, iterations, 0, options, out, NULL);
  if (st != DATAMUNGE_OK) datamunge_algorithms_PowerIterationRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_power_iteration_trace(const double* const* rows, const size_t* widths, size_t n,
                                                            const double* start, size_t start_size, int iterations,
                                                            datamunge_algorithms_PowerIterationOptions options,
                                                            datamunge_algorithms_PowerIterationTrace* out) {
  memset(out, 0, sizeof *out);
  static const double empty = 0.0;
  const datamunge_status st =
      pi_produce(rows, widths, n, start ? start : &empty, start_size, iterations, 0, options, &out->run, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_PowerIterationTrace_free(out);
  return st;
}
