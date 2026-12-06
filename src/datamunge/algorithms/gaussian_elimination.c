/** @file gaussian_elimination.c
 *  @brief Checked scalar Gaussian elimination with actual-time histories, without numerical replay.
 */
#include <datamunge/algorithms/gaussian_elimination.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_GaussianEliminationRun Run;
typedef datamunge_algorithms_GaussianEliminationTrace Trace;
typedef datamunge_algorithms_GaussianEliminationEvent Event;

/** @brief sizeof(std::vector<T>) and sizeof(GaussianEliminationEvent) under libstdc++ (container max_size()). */
#define GAUSS_VECTOR_BYTES 24u
#define GAUSS_EVENT_BYTES 152u

/** @brief Checked addition ("Gaussian count addition"). */
static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (a > SIZE_MAX - b) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gaussian count addition");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief Checked multiplication ("Gaussian count multiplication"). */
static datamunge_status mul(size_t a, size_t b, size_t* out) {
  if (b && a > SIZE_MAX / b) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gaussian count multiplication");
  *out = a * b;
  return DATAMUNGE_OK;
}

/** @brief Container capacities, then n * n. */
static datamunge_status cells(size_t n, size_t* out) {
  if (n > (size_t)PTRDIFF_MAX / GAUSS_VECTOR_BYTES || n > (size_t)PTRDIFF_MAX / sizeof(double) ||
      n > (size_t)PTRDIFF_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gaussian matrix dimension");
  return mul(n, n, out);
}

/** @brief Checks work counters; yields the maximum event count n(n-1)/2 + 2n. */
static datamunge_status events(size_t n, size_t* out) {
  size_t sq = 0, pairs = 0, ab = 0, abc = 0, twon = 0;
  DATAMUNGE_TRY(cells(n, &sq));
  if (!n) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(n % 2 ? mul(n, (n - 1) / 2, &pairs) : mul(n / 2, n - 1, &pairs));
  size_t a = n, b = n - 1, c = 0;
  DATAMUNGE_TRY(add(n, 1, &c));
  if (a % 3 == 0) a /= 3;
  else if (b % 3 == 0) b /= 3;
  else c /= 3;
  DATAMUNGE_TRY(mul(a, b, &ab));
  DATAMUNGE_TRY(mul(ab, c, &abc));
  DATAMUNGE_TRY(mul(2, n, &twon));
  return add(pairs, twon, out);
}

/** @brief Shapes, then finite entries; yields the largest absolute coefficient. */
static datamunge_status validate(const double* const* rows, const size_t* widths, size_t n, const double* b,
                                 size_t b_size, double* maximum) {
  if (b_size != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gaussian RHS length");
  for (size_t i = 0; i < n; ++i)
    if (widths[i] != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gaussian square shape");
  double m = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) {
      const double v = rows[i][j];
      if (!isfinite(v)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gaussian finite coefficients");
      const double f = fabs(v);
      m = m < f ? f : m;
    }
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(b[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gaussian finite RHS");
  *maximum = m;
  return DATAMUNGE_OK;
}

/** @brief Positive finite cutoff. */
static datamunge_status control(double cutoff) {
  if (!(cutoff > 0) || !isfinite(cutoff))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gaussian positive finite cutoff");
  return DATAMUNGE_OK;
}

/** @brief Stored double assignment must be finite. */
static datamunge_status check_finite(double v) {
  if (!isfinite(v)) return datamunge_error(DATAMUNGE_OVERFLOW, "Gaussian nonfinite stored arithmetic");
  return DATAMUNGE_OK;
}

/** @brief Widened arithmetic must be finite. */
static datamunge_status wide(long double v, long double* out) {
  if (!isfinite(v)) return datamunge_error(DATAMUNGE_OVERFLOW, "Gaussian residual arithmetic");
  *out = v;
  return DATAMUNGE_OK;
}

/** @brief Out-of-memory status. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "Gaussian elimination: out of memory");
}

/** @brief Library-allocated copy of @p count elements of @p size bytes (NULL for 0 with *ok set). */
static void* dup(const void* src, size_t count, size_t size, int* ok) {
  if (!count) return NULL;
  void* p = datamunge_alloc(count * size);
  if (!p) {
    *ok = 0;
    return NULL;
  }
  memcpy(p, src, count * size);
  return p;
}

/** @brief Appends one snapshot when tracing. */
static datamunge_status capture(Trace* t, const char* kind, size_t col, size_t row, double value, const double* a,
                                const double* b, const double* x, size_t x_size, const size_t* order, size_t n) {
  if (!t) return DATAMUNGE_OK;
  Event* e = &t->events[t->event_count];
  memset(e, 0, sizeof *e);
  int ok = 1;
  e->kind = kind;
  e->column = col;
  e->row = row;
  e->value = value;
  e->matrix = (double*)dup(a, n * n, sizeof(double), &ok);
  e->rhs = (double*)dup(b, n, sizeof(double), &ok);
  e->x = (double*)dup(x, x_size, sizeof(double), &ok);
  e->x_size = x_size;
  e->row_order = (size_t*)dup(order, n, sizeof(size_t), &ok);
  ++t->event_count; /* counted so a partial snapshot is released */
  if (!ok) return no_memory();
  t->captured_entries += 1 + n + n * n + n + x_size + n;
  return DATAMUNGE_OK;
}

/** @brief Final observed growth. */
static datamunge_status finish(Run* out) {
  if (!out->initial_max) {
    out->growth = 1;
    return DATAMUNGE_OK;
  }
  return wide((long double)out->max_coefficient / out->initial_max, &out->growth);
}

/** @brief The ordered double recurrence (inputs already checked); @p out is zeroed by the caller. */
static datamunge_status run(const double* const* rows, size_t n, const double* bin, double cutoff,
                            double initial_max, Trace* trace, Run* out) {
  out->n = n;
  out->cutoff = cutoff;
  out->initial_max = out->max_coefficient = initial_max;
  out->growth = 1;
  if (n) {
    out->upper = (double*)datamunge_alloc(n * n * sizeof(double));
    out->rhs = (double*)datamunge_alloc(n * sizeof(double));
    out->row_order = (size_t*)datamunge_alloc(n * sizeof(size_t));
    if (!out->upper || !out->rhs || !out->row_order) return no_memory();
    for (size_t i = 0; i < n; ++i) memcpy(out->upper + i * n, rows[i], n * sizeof(double));
    memcpy(out->rhs, bin, n * sizeof(double));
  }
  double* a = out->upper;
  double* b = out->rhs;
  size_t* order = out->row_order;
  datamunge_algorithms_GaussianEliminationWork* w = &out->work;
  for (size_t i = 0; i < n; ++i) order[i] = i;
  for (size_t col = 0; col < n; ++col) {
    size_t pivot = col;
    for (size_t r = col + 1; r < n; ++r) {
      ++w->pivot_comparisons;
      if (fabs(a[r * n + col]) > fabs(a[pivot * n + col])) pivot = r;
    }
    if (fabs(a[pivot * n + col]) < cutoff) {
      DATAMUNGE_TRY(capture(trace, "reject", col, pivot, a[pivot * n + col], a, b, NULL, 0, order, n));
      return finish(out);
    }
    if (pivot != col) {
      ++w->row_swaps;
      for (size_t j = 0; j < n; ++j) {
        const double t = a[col * n + j];
        a[col * n + j] = a[pivot * n + j];
        a[pivot * n + j] = t;
      }
      const double tb = b[col];
      b[col] = b[pivot];
      b[pivot] = tb;
      const size_t to = order[col];
      order[col] = order[pivot];
      order[pivot] = to;
    }
    ++out->accepted_pivots;
    DATAMUNGE_TRY(capture(trace, "pivot", col, pivot, a[col * n + col], a, b, NULL, 0, order, n));
    for (size_t r = col + 1; r < n; ++r) {
      const double factor = a[r * n + col] / a[col * n + col];
      DATAMUNGE_TRY(check_finite(factor));
      const double ff = fabs(factor);
      out->max_multiplier = out->max_multiplier < ff ? ff : out->max_multiplier;
      for (size_t c = col; c < n; ++c) {
        a[r * n + c] -= factor * a[col * n + c];
        DATAMUNGE_TRY(check_finite(a[r * n + c]));
        const double v = fabs(a[r * n + c]);
        out->max_coefficient = out->max_coefficient < v ? v : out->max_coefficient;
        ++w->coefficient_updates;
      }
      b[r] -= factor * b[col];
      DATAMUNGE_TRY(check_finite(b[r]));
      ++w->rhs_updates;
      ++w->eliminations;
      DATAMUNGE_TRY(capture(trace, "eliminate", col, r, factor, a, b, NULL, 0, order, n));
    }
  }
  double* x = NULL;
  if (n) {
    x = (double*)datamunge_alloc(n * sizeof(double));
    if (!x) return no_memory();
    for (size_t i = 0; i < n; ++i) x[i] = 0.0;
  }
  out->x = x;
  for (size_t i = n; i-- > 0;) {
    double s = b[i];
    for (size_t j = i + 1; j < n; ++j) {
      s -= a[i * n + j] * x[j];
      DATAMUNGE_TRY(check_finite(s));
      ++w->back_products;
    }
    x[i] = s / a[i * n + i];
    DATAMUNGE_TRY(check_finite(x[i]));
    ++w->back_divisions;
    DATAMUNGE_TRY(capture(trace, "back", i, i, x[i], a, b, x, n, order, n));
  }
  out->solved = true;
  return finish(out);
}

void datamunge_algorithms_GaussianEliminationRun_free(Run* r) {
  if (!r) return;
  datamunge_free(r->x);
  datamunge_free(r->upper);
  datamunge_free(r->rhs);
  datamunge_free(r->row_order);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_GaussianEliminationTrace_free(Trace* t) {
  if (!t) return;
  datamunge_free(t->input);
  datamunge_free(t->rhs);
  datamunge_algorithms_GaussianEliminationRun_free(&t->run);
  for (size_t i = 0; i < t->event_count; ++i) {
    datamunge_free(t->events[i].matrix);
    datamunge_free(t->events[i].rhs);
    datamunge_free(t->events[i].x);
    datamunge_free(t->events[i].row_order);
  }
  datamunge_free(t->events);
  memset(t, 0, sizeof *t);
}

void datamunge_algorithms_GaussianResidualSummary_free(datamunge_algorithms_GaussianResidualSummary* s) {
  if (!s) return;
  datamunge_free(s->residual);
  memset(s, 0, sizeof *s);
}

datamunge_status datamunge_algorithms_gaussian_elimination_trace_entries(size_t n, size_t* out) {
  size_t count = 0, square = 0, twon = 0, fourn = 0, inner = 0, inner1 = 0, prod = 0, head = 0;
  DATAMUNGE_TRY(events(n, &count));
  DATAMUNGE_TRY(cells(n, &square));
  if (count > (size_t)PTRDIFF_MAX / GAUSS_EVENT_BYTES)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gaussian event capacity");
  DATAMUNGE_TRY(mul(4, n, &fourn));
  DATAMUNGE_TRY(add(square, fourn, &inner));
  DATAMUNGE_TRY(add(1, inner, &inner1));
  DATAMUNGE_TRY(mul(count, inner1, &prod));
  DATAMUNGE_TRY(mul(2, n, &twon));
  DATAMUNGE_TRY(add(square, twon, &head));
  return add(head, prod, out);
}

datamunge_status datamunge_algorithms_gaussian_elimination(const double* const* rows, const size_t* widths, size_t n,
                                                          const double* b, size_t b_size, bool* solved, double* x) {
  double maximum = 0;
  size_t count = 0;
  DATAMUNGE_TRY(validate(rows, widths, n, b, b_size, &maximum));
  DATAMUNGE_TRY(events(n, &count));
  Run r;
  memset(&r, 0, sizeof r);
  const datamunge_status s = run(rows, n, b, 1e-12, maximum, NULL, &r);
  if (s == DATAMUNGE_OK) {
    *solved = r.solved;
    if (r.solved && n) memcpy(x, r.x, n * sizeof(double));
  }
  datamunge_algorithms_GaussianEliminationRun_free(&r);
  return s;
}

datamunge_status datamunge_algorithms_gaussian_elimination_solve(const double* const* rows, const size_t* widths,
                                                                size_t n, const double* b, size_t b_size,
                                                                double cutoff, Run* out) {
  double maximum = 0;
  size_t count = 0;
  DATAMUNGE_TRY(validate(rows, widths, n, b, b_size, &maximum));
  DATAMUNGE_TRY(control(cutoff));
  DATAMUNGE_TRY(events(n, &count));
  Run r;
  memset(&r, 0, sizeof r);
  const datamunge_status s = run(rows, n, b, cutoff, maximum, NULL, &r);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_GaussianEliminationRun_free(&r);
    return s;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_gaussian_elimination_trace(const double* const* rows, const size_t* widths,
                                                                size_t n, const double* b, size_t b_size,
                                                                size_t max_entries, double cutoff, Trace* out) {
  double maximum = 0;
  size_t bound = 0, count = 0, square = 0, twon = 0;
  DATAMUNGE_TRY(validate(rows, widths, n, b, b_size, &maximum));
  DATAMUNGE_TRY(control(cutoff));
  DATAMUNGE_TRY(datamunge_algorithms_gaussian_elimination_trace_entries(n, &bound));
  if (max_entries && bound > max_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gaussian whole history quota");
  DATAMUNGE_TRY(events(n, &count));
  Trace t;
  memset(&t, 0, sizeof t);
  datamunge_status s = DATAMUNGE_OK;
  t.n = n;
  if (n) {
    t.input = (double*)datamunge_alloc(n * n * sizeof(double));
    t.rhs = (double*)datamunge_alloc(n * sizeof(double));
    t.events = (Event*)datamunge_alloc(count * sizeof(Event));
    if (!t.input || !t.rhs || !t.events) s = no_memory();
    else {
      for (size_t i = 0; i < n; ++i) memcpy(t.input + i * n, rows[i], n * sizeof(double));
      memcpy(t.rhs, b, n * sizeof(double));
    }
  }
  if (s == DATAMUNGE_OK) s = cells(n, &square);
  if (s == DATAMUNGE_OK) s = mul(2, n, &twon);
  if (s == DATAMUNGE_OK) s = add(square, twon, &t.captured_entries);
  if (s == DATAMUNGE_OK) s = run(rows, n, b, cutoff, maximum, &t, &t.run);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_GaussianEliminationTrace_free(&t);
    return s;
  }
  *out = t;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_gaussian_elimination_example(double a[9], double b[3]) {
  static const double A[9] = {2, 1, -1, -3, -1, 2, -2, 1, 2};
  static const double B[3] = {8, -11, -3};
  memcpy(a, A, sizeof A);
  memcpy(b, B, sizeof B);
}

datamunge_status datamunge_algorithms_gaussian_elimination_growth_matrix(size_t n, size_t max_entries, double** out) {
  size_t square = 0, entries = 0;
  DATAMUNGE_TRY(cells(n, &square));
  DATAMUNGE_TRY(add(n, square, &entries));
  if (max_entries && entries > max_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gaussian growth matrix quota");
  double* a = NULL;
  if (n) {
    a = (double*)datamunge_alloc(square * sizeof(double));
    if (!a) return no_memory();
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < n; ++j) a[i * n + j] = (i == j || j == n - 1) ? 1 : (i > j ? -1 : 0);
  }
  *out = a;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_gaussian_residual_summary(const double* const* rows, const size_t* widths,
                                                               size_t n, const double* b, size_t b_size,
                                                               const double* x, size_t x_size,
                                                               datamunge_algorithms_GaussianResidualSummary* out) {
  double maximum = 0;
  size_t square = 0;
  DATAMUNGE_TRY(validate(rows, widths, n, b, b_size, &maximum));
  if (x_size != b_size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gaussian candidate length");
  for (size_t i = 0; i < x_size; ++i)
    if (!isfinite(x[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gaussian finite candidate");
  DATAMUNGE_TRY(cells(n, &square));
  datamunge_algorithms_GaussianResidualSummary s;
  memset(&s, 0, sizeof s);
  s.n = n;
  if (n) {
    s.residual = (long double*)datamunge_alloc(n * sizeof(long double));
    if (!s.residual) return no_memory();
  }
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < x_size; ++i) {
    const long double v = fabsl((long double)x[i]);
    s.x_inf = s.x_inf < v ? v : s.x_inf;
  }
  for (size_t i = 0; i < n && st == DATAMUNGE_OK; ++i) {
    long double product = 0, rowsum = 0, t = 0;
    for (size_t j = 0; j < x_size; ++j) {
      if ((st = wide((long double)rows[i][j] * x[j], &t)) != DATAMUNGE_OK) break;
      if ((st = wide(product + t, &product)) != DATAMUNGE_OK) break;
      if ((st = wide(rowsum + fabsl((long double)rows[i][j]), &rowsum)) != DATAMUNGE_OK) break;
    }
    if (st != DATAMUNGE_OK) break;
    if ((st = wide((long double)b[i] - product, &s.residual[i])) != DATAMUNGE_OK) break;
    const long double r = fabsl(s.residual[i]), bb = fabsl((long double)b[i]);
    s.residual_inf = s.residual_inf < r ? r : s.residual_inf;
    s.matrix_inf = s.matrix_inf < rowsum ? rowsum : s.matrix_inf;
    s.b_inf = s.b_inf < bb ? bb : s.b_inf;
  }
  long double prod = 0, denominator = 0;
  if (st == DATAMUNGE_OK) st = wide(s.matrix_inf * s.x_inf, &prod);
  if (st == DATAMUNGE_OK) st = wide(prod + s.b_inf, &denominator);
  if (st == DATAMUNGE_OK) {
    if (denominator) st = wide(s.residual_inf / denominator, &s.backward_error);
    else s.backward_error = 0;
  }
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_GaussianResidualSummary_free(&s);
    return st;
  }
  *out = s;
  return DATAMUNGE_OK;
}
