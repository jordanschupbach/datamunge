/** @file lanczos_iteration.c
 *  @brief Checked original-order dense Lanczos producer with optional stage capture (see lanczos_iteration.h). */
#include <datamunge/algorithms/lanczos_iteration.h>
#include <datamunge/base/alloc.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/** @brief Checked addition. */
static datamunge_status lz_add(size_t* count, size_t amount) {
  if (amount > SIZE_MAX - *count) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Lanczos count overflow");
  *count += amount;
  return DATAMUNGE_OK;
}

/** @brief Nonfinite arithmetic status. */
static datamunge_status lz_nonfinite(void) {
  return datamunge_error(DATAMUNGE_OVERFLOW, "Lanczos nonfinite arithmetic");
}

/** @brief Stores @p x in @p out when finite. */
#define LZ_FINITE(out, x)                       \
  do {                                          \
    const double lz_v_ = (x);                   \
    if (!isfinite(lz_v_)) return lz_nonfinite(); \
    (out) = lz_v_;                              \
  } while (0)

/** @brief Grows @p *p for @p need elements of @p elem bytes. */
static datamunge_status lz_reserve(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t c = *cap ? *cap : 8;
  while (c < need) c = c > SIZE_MAX / 2 ? need : 2 * c;
  if (c > (size_t)PTRDIFF_MAX / elem) return DATAMUNGE_NO_MEMORY;
  void* q = datamunge_realloc(*p, c * elem);
  if (!q) return DATAMUNGE_NO_MEMORY;
  *p = q;
  *cap = c;
  return DATAMUNGE_OK;
}

/** @brief Validation of steps, shape, finiteness and exact symmetry. */
static datamunge_status lz_validate(const double* a, size_t n, const double* b, size_t b_size, int m) {
  if (m < 0 || b_size != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lanczos steps/shape");
  for (size_t i = 0; i < n; ++i)
    for (size_t k = 0; k < n; ++k)
      if (!isfinite(a[i * n + k])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lanczos finite matrix");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(b[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lanczos finite start");
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < i; ++j)
      if (a[i * n + j] != a[j * n + i])
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lanczos exact symmetry required");
  return DATAMUNGE_OK;
}

/** @brief Run state: work, optional capture and storage capacities. */
typedef struct lz_state {
  datamunge_algorithms_LanczosTrace* trace; /**< Capture target or NULL. */
  size_t cap;                               /**< Record ceiling, zero off. */
  datamunge_algorithms_LanczosWork work;    /**< Counters. */
  size_t alpha_cap, beta_cap, basis_cap, step_cap, vec_cap, proj_cap; /**< Capacities. */
} lz_state;

/** @brief Admits records in trace mode. */
static datamunge_status lz_admit(lz_state* o, size_t amount) {
  if (!o->trace) return DATAMUNGE_OK;
  size_t next = o->trace->captured_entries;
  DATAMUNGE_TRY(lz_add(&next, amount));
  if (o->cap && next > o->cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Lanczos trace quota");
  o->trace->captured_entries = next;
  return DATAMUNGE_OK;
}

/** @brief Counted sequential finite dot product. */
static datamunge_status lz_dot(const double* x, const double* y, size_t n, lz_state* o, double* out) {
  DATAMUNGE_TRY(lz_add(&o->work.dot_products, 1));
  double sum = 0;
  for (size_t i = 0; i < n; ++i) {
    double p;
    LZ_FINITE(p, x[i] * y[i]);
    LZ_FINITE(sum, sum + p);
  }
  *out = sum;
  return DATAMUNGE_OK;
}

/** @brief Counted norm with a widened hypot fallback on square overflow/underflow. */
static datamunge_status lz_norm(const double* x, size_t n, lz_state* o, double* out) {
  DATAMUNGE_TRY(lz_add(&o->work.norm_evaluations, 1));
  double squares = 0;
  bool nonzero = false;
  for (size_t i = 0; i < n; ++i) {
    squares += x[i] * x[i];
    nonzero |= x[i] != 0;
  }
  if (isfinite(squares) && (squares > 0 || !nonzero)) {
    *out = sqrt(squares);
    return DATAMUNGE_OK;
  }
  long double wide = 0;
  for (size_t i = 0; i < n; ++i) wide = hypotl(wide, (long double)x[i]);
  if (!isfinite(wide) || wide > DBL_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "Lanczos norm range");
  LZ_FINITE(*out, (double)wide);
  return DATAMUNGE_OK;
}

/** @brief The producer; @p v, @p w, @p previous are n-element scratch buffers. */
static datamunge_status lz_iterate(const double* a, size_t n, int requested, lz_state* o,
                                   datamunge_algorithms_LanczosResult* res, double* v, double* w, double* previous) {
  datamunge_algorithms_LanczosTrace* t = o->trace;
  double b0;
  DATAMUNGE_TRY(lz_norm(v, n, o, &b0));
  if (t) t->initial_norm = b0;
  if (b0 == 0) {
    if (t) t->stop = DATAMUNGE_ALGORITHMS_LANCZOS_ZERO_START;
    return DATAMUNGE_OK;
  }
  for (size_t i = 0; i < n; ++i) LZ_FINITE(v[i], v[i] / b0);
  for (size_t i = 0; i < n; ++i) previous[i] = 0;
  double beta_previous = 0;
  const size_t limit = (size_t)requested < n ? (size_t)requested : n;
  for (size_t j = 0; j < limit; ++j) {
    if (t) {
      if (n > (SIZE_MAX - 1) / 3) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Lanczos stage geometry");
      DATAMUNGE_TRY(lz_admit(o, 1 + 3 * n));
    }
    DATAMUNGE_TRY(lz_reserve((void**)&res->basis, &o->basis_cap, (res->basis_count + 1) * n, sizeof(double)));
    memcpy(res->basis + res->basis_count * n, v, n * sizeof(double));
    ++res->basis_count;
    DATAMUNGE_TRY(lz_add(&o->work.matvecs, 1));
    for (size_t i = 0; i < n; ++i) w[i] = 0;
    for (size_t i = 0; i < n; ++i)
      for (size_t k = 0; k < n; ++k) {
        double p;
        LZ_FINITE(p, a[i * n + k] * v[k]);
        LZ_FINITE(w[i], w[i] + p);
        DATAMUNGE_TRY(lz_add(&o->work.matrix_products, 1));
      }
    double* sv = NULL;
    if (t) {
      DATAMUNGE_TRY(lz_reserve((void**)&t->step_vectors, &o->vec_cap, (t->step_count + 1) * 3 * n, sizeof(double)));
      sv = t->step_vectors + t->step_count * 3 * n;
      memcpy(sv, w, n * sizeof(double));
    }
    double alpha = 0;
    DATAMUNGE_TRY(lz_dot(v, w, n, o, &alpha));
    DATAMUNGE_TRY(lz_reserve((void**)&res->alpha, &o->alpha_cap, res->alpha_size + 1, sizeof(double)));
    res->alpha[res->alpha_size++] = alpha;
    for (size_t i = 0; i < n; ++i) {
      double p, q, s;
      LZ_FINITE(p, alpha * v[i]);
      LZ_FINITE(q, beta_previous * previous[i]);
      LZ_FINITE(s, p + q);
      LZ_FINITE(w[i], w[i] - s);
    }
    if (sv) memcpy(sv + n, w, n * sizeof(double));
    for (size_t qi = 0; qi < res->basis_count; ++qi) {
      DATAMUNGE_TRY(lz_admit(o, 1));
      const double* q = res->basis + qi * n;
      double h = 0;
      DATAMUNGE_TRY(lz_dot(q, w, n, o, &h));
      for (size_t i = 0; i < n; ++i) {
        double p;
        LZ_FINITE(p, h * q[i]);
        LZ_FINITE(w[i], w[i] - p);
      }
      DATAMUNGE_TRY(lz_add(&o->work.reorth_projections, 1));
      if (t) {
        DATAMUNGE_TRY(lz_reserve((void**)&t->projections, &o->proj_cap, t->projection_count + 1, sizeof *t->projections));
        const datamunge_algorithms_LanczosProjection pr = {j, qi, h};
        t->projections[t->projection_count++] = pr;
      }
    }
    double beta;
    DATAMUNGE_TRY(lz_norm(w, n, o, &beta));
    if (j + 1 < (size_t)requested) {
      DATAMUNGE_TRY(lz_reserve((void**)&res->beta, &o->beta_cap, res->beta_size + 1, sizeof(double)));
      res->beta[res->beta_size++] = beta;
    }
    if (t) {
      DATAMUNGE_TRY(lz_reserve((void**)&t->steps, &o->step_cap, t->step_count + 1, sizeof *t->steps));
      memcpy(sv + 2 * n, w, n * sizeof(double));
      const datamunge_algorithms_LanczosStep st = {j, alpha, beta_previous, beta};
      t->steps[t->step_count++] = st;
    }
    if (beta < 1e-12) {
      if (t) t->stop = DATAMUNGE_ALGORITHMS_LANCZOS_INVARIANT_SUBSPACE;
      break;
    }
    if (j + 1 == limit) {
      if (t) t->stop = limit == n ? DATAMUNGE_ALGORITHMS_LANCZOS_DIMENSION_LIMIT : DATAMUNGE_ALGORITHMS_LANCZOS_STEP_LIMIT;
      break;
    }
    memcpy(previous, v, n * sizeof(double));
    beta_previous = beta;
    for (size_t i = 0; i < n; ++i) LZ_FINITE(v[i], w[i] / beta);
  }
  return DATAMUNGE_OK;
}

/** @brief Validated run: admission, trivial exits and the iteration. */
static datamunge_status lz_run(const double* a, size_t n, const double* b, int requested, lz_state* o,
                               datamunge_algorithms_LanczosResult* res) {
  memset(res, 0, sizeof *res);
  res->dimension = n;
  if (o->trace) {
    if (n && n > SIZE_MAX / n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Lanczos original matrix geometry");
    DATAMUNGE_TRY(lz_admit(o, n * n));
    DATAMUNGE_TRY(lz_admit(o, n));
  }
  if (n == 0) {
    if (o->trace) o->trace->stop = DATAMUNGE_ALGORITHMS_LANCZOS_EMPTY;
    return DATAMUNGE_OK;
  }
  if (requested == 0) return DATAMUNGE_OK;
  if (n > (size_t)PTRDIFF_MAX / (3 * sizeof(double))) return DATAMUNGE_NO_MEMORY;
  double* scratch = datamunge_alloc(3 * n * sizeof(double));
  if (!scratch) return DATAMUNGE_NO_MEMORY;
  memcpy(scratch, b, n * sizeof(double));
  const datamunge_status st = lz_iterate(a, n, requested, o, res, scratch, scratch + n, scratch + 2 * n);
  datamunge_free(scratch);
  return st;
}

datamunge_status datamunge_algorithms_lanczos_iteration(const double* a, size_t n, const double* b, size_t b_size,
                                                        int m, datamunge_algorithms_LanczosResult* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(lz_validate(a, n, b, b_size, m));
  lz_state o;
  memset(&o, 0, sizeof o);
  const datamunge_status st = lz_run(a, n, b, m, &o, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_LanczosResult_free(out);
  return st;
}

datamunge_status datamunge_algorithms_lanczos_trace(const double* a, size_t n, const double* b, size_t b_size, int m,
                                                    size_t max_entries, datamunge_algorithms_LanczosTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(lz_validate(a, n, b, b_size, m));
  lz_state o;
  memset(&o, 0, sizeof o);
  o.trace = out;
  o.cap = max_entries;
  const datamunge_status st = lz_run(a, n, b, m, &o, &out->result);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_LanczosTrace_free(out);
    return st;
  }
  out->work = o.work;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_LanczosResult_free(datamunge_algorithms_LanczosResult* result) {
  if (!result) return;
  datamunge_free(result->alpha);
  datamunge_free(result->beta);
  datamunge_free(result->basis);
  memset(result, 0, sizeof *result);
}

void datamunge_algorithms_LanczosTrace_free(datamunge_algorithms_LanczosTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_LanczosResult_free(&trace->result);
  datamunge_free(trace->steps);
  datamunge_free(trace->step_vectors);
  datamunge_free(trace->projections);
  memset(trace, 0, sizeof *trace);
}
