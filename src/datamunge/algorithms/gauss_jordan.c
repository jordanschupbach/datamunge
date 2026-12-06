/** @file gauss_jordan.c
 *  @brief Checked Gauss-Jordan reduction, snapshots and inverse residuals (C port of
 *         gauss_jordan.cpp).
 *
 *  Container capacity checks reproduce the C++ max_size() limits of the original containers
 *  (element sizes 8, 16 and 24 bytes, and 152 bytes per C++ GaussJordanEvent).
 */
#include <datamunge/algorithms/gauss_jordan.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define GJ_MAX_VECTOR_F64 ((size_t)PTRDIFF_MAX / 8)   /* std::vector<double> */
#define GJ_MAX_VECTOR_ROWS ((size_t)PTRDIFF_MAX / 24) /* std::vector<std::vector<...>> */
#define GJ_MAX_VECTOR_F80 ((size_t)PTRDIFF_MAX / 16)  /* std::vector<long double> */
#define GJ_MAX_EVENTS ((size_t)PTRDIFF_MAX / 152)     /* std::vector<GaussJordanEvent> */

typedef datamunge_algorithms_GaussJordanRun gj_run;
typedef datamunge_algorithms_GaussJordanTrace gj_trace;

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (a > SIZE_MAX - b) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gauss-Jordan count sum");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status mul(size_t a, size_t b, size_t* out) {
  if (b && a > SIZE_MAX / b) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gauss-Jordan count product");
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status cells(size_t n, size_t* out) {
  if (n > GJ_MAX_VECTOR_ROWS || n > GJ_MAX_VECTOR_F64)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gauss-Jordan dimensions");
  return mul(n, n, out);
}

static datamunge_status events(size_t n, size_t* out) {
  size_t square = 0, ignored = 0;
  DATAMUNGE_TRY(cells(n, &square));
  if (n) DATAMUNGE_TRY(mul(square, n - 1, &ignored));
  return add(square, n, out);
}

static datamunge_status square_check(const double* const* rows, const size_t* widths, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (widths[i] != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gauss-Jordan square shape");
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j)
      if (!isfinite(rows[i][j])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gauss-Jordan finite coefficients");
  return DATAMUNGE_OK;
}

static datamunge_status validate(const double* const* rows, const size_t* widths, size_t n, const double* b,
                                 size_t b_size, double cutoff) {
  if (n != b_size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gauss-Jordan RHS length");
  DATAMUNGE_TRY(square_check(rows, widths, n));
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(b[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gauss-Jordan finite RHS");
  if (!(cutoff > 0) || !isfinite(cutoff))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gauss-Jordan positive finite cutoff");
  return DATAMUNGE_OK;
}

void datamunge_algorithms_GaussJordanRun_free(gj_run* run) {
  if (!run) return;
  datamunge_free(run->x);
  datamunge_free(run->inverse);
  datamunge_free(run->reduced);
  datamunge_free(run->rhs);
  datamunge_free(run->row_order);
  memset(run, 0, sizeof *run);
}

void datamunge_algorithms_GaussJordanTrace_free(gj_trace* trace) {
  if (!trace) return;
  datamunge_free(trace->input);
  datamunge_free(trace->rhs);
  datamunge_algorithms_GaussJordanRun_free(&trace->run);
  datamunge_free(trace->events);
  datamunge_free(trace->snapshot_values);
  datamunge_free(trace->snapshot_orders);
  memset(trace, 0, sizeof *trace);
}

void datamunge_algorithms_InverseResidualSummary_free(datamunge_algorithms_InverseResidualSummary* s) {
  if (!s) return;
  datamunge_free(s->left_product);
  datamunge_free(s->right_product);
  memset(s, 0, sizeof *s);
}

datamunge_status datamunge_algorithms_gauss_jordan_trace_entries(size_t n, size_t* out) {
  size_t count = 0, square = 0;
  DATAMUNGE_TRY(events(n, &count));
  DATAMUNGE_TRY(cells(n, &square));
  if (count > GJ_MAX_EVENTS) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gauss-Jordan event capacity");
  size_t n4 = 0, sq2 = 0, inner = 0, per = 0, total = 0, n2 = 0, head = 0;
  DATAMUNGE_TRY(mul(4, n, &n4));
  DATAMUNGE_TRY(mul(2, square, &sq2));
  DATAMUNGE_TRY(add(sq2, n4, &inner));
  DATAMUNGE_TRY(add(1, inner, &per));
  DATAMUNGE_TRY(mul(count, per, &total));
  DATAMUNGE_TRY(mul(2, n, &n2));
  DATAMUNGE_TRY(add(square, n2, &head));
  return add(head, total, out);
}

/* Snapshot storage of a trace under construction. */
typedef struct capture_buf {
  gj_trace* trace;
  size_t cap;
} capture_buf;

static datamunge_status capture(capture_buf* cb, const char* kind, size_t col, size_t row, double value, size_t n,
                                const double* a, const double* inv, const double* b, const size_t* order) {
  if (!cb) return DATAMUNGE_OK;
  gj_trace* t = cb->trace;
  const size_t stride = 2 * n * n + n;
  if (t->event_count == cb->cap) {
    const size_t c = cb->cap ? 2 * cb->cap : 16;
    datamunge_algorithms_GaussJordanEvent* e =
        (datamunge_algorithms_GaussJordanEvent*)datamunge_realloc(t->events, c * sizeof *e);
    if (!e) return oom();
    t->events = e;
    if (stride) {
      double* v = (double*)datamunge_realloc(t->snapshot_values, c * stride * sizeof(double));
      if (!v) return oom();
      t->snapshot_values = v;
      size_t* o = (size_t*)datamunge_realloc(t->snapshot_orders, c * n * sizeof(size_t));
      if (!o) return oom();
      t->snapshot_orders = o;
    }
    cb->cap = c;
  }
  const size_t i = t->event_count++;
  datamunge_algorithms_GaussJordanEvent* e = &t->events[i];
  e->kind = kind;
  e->column = col;
  e->row = row;
  e->value = value;
  if (stride) {
    double* v = t->snapshot_values + i * stride;
    memcpy(v, a, n * n * sizeof(double));
    memcpy(v + n * n, inv, n * n * sizeof(double));
    memcpy(v + 2 * n * n, b, n * sizeof(double));
    memcpy(t->snapshot_orders + i * n, order, n * sizeof(size_t));
  }
  t->captured_entries += 1 + 2 * n * n + 4 * n;
  return DATAMUNGE_OK;
}

static void swap_rows(double* m, size_t n, size_t r, size_t s) {
  for (size_t k = 0; k < n; ++k) {
    const double t = m[r * n + k];
    m[r * n + k] = m[s * n + k];
    m[s * n + k] = t;
  }
}

static datamunge_status check_finite(double v) {
  if (!isfinite(v)) return datamunge_error(DATAMUNGE_OVERFLOW, "Gauss-Jordan nonfinite stored arithmetic");
  return DATAMUNGE_OK;
}

/* Reduces the owned blocks out->reduced (A) and out->rhs (b); inv is the identity block. */
static datamunge_status reduce(gj_run* out, double* inv, capture_buf* cb) {
  const size_t n = out->n;
  double* a = out->reduced;
  double* b = out->rhs;
  size_t* order = out->row_order;
  for (size_t i = 0; i < n; ++i) order[i] = i;
  for (size_t i = 0; i < n * n; ++i) inv[i] = 0.0;
  for (size_t i = 0; i < n; ++i) {
    inv[i * n + i] = 1.0;
    ++out->work.identity_diagonal_writes;
  }
  for (size_t col = 0; col < n; ++col) {
    size_t pivot = col;
    for (size_t r = col + 1; r < n; ++r) {
      ++out->work.pivot_comparisons;
      if (fabs(a[r * n + col]) > fabs(a[pivot * n + col])) pivot = r;
    }
    if (fabs(a[pivot * n + col]) < out->cutoff)
      return capture(cb, "reject", col, pivot, a[pivot * n + col], n, a, inv, b, order);
    if (pivot != col) ++out->work.row_swaps;
    if (pivot != col) {
      swap_rows(a, n, col, pivot);
      swap_rows(inv, n, col, pivot);
      const double tb = b[col];
      b[col] = b[pivot];
      b[pivot] = tb;
      const size_t to = order[col];
      order[col] = order[pivot];
      order[pivot] = to;
    }
    ++out->accepted_pivots;
    DATAMUNGE_TRY(capture(cb, "pivot", col, pivot, a[col * n + col], n, a, inv, b, order));
    const double d = a[col * n + col];
    for (size_t k = 0; k < n; ++k) {
      a[col * n + k] /= d;
      DATAMUNGE_TRY(check_finite(a[col * n + k]));
      ++out->work.a_divisions;
      inv[col * n + k] /= d;
      DATAMUNGE_TRY(check_finite(inv[col * n + k]));
      ++out->work.transform_divisions;
    }
    b[col] /= d;
    DATAMUNGE_TRY(check_finite(b[col]));
    ++out->work.rhs_divisions;
    ++out->work.normalizations;
    DATAMUNGE_TRY(capture(cb, "normalize", col, col, d, n, a, inv, b, order));
    for (size_t r = 0; r < n; ++r) {
      if (r == col) continue;
      const double f = a[r * n + col];
      if (out->max_clear_factor < fabs(f)) out->max_clear_factor = fabs(f);
      for (size_t k = 0; k < n; ++k) {
        a[r * n + k] -= f * a[col * n + k];
        DATAMUNGE_TRY(check_finite(a[r * n + k]));
        ++out->work.a_updates;
        inv[r * n + k] -= f * inv[col * n + k];
        DATAMUNGE_TRY(check_finite(inv[r * n + k]));
        ++out->work.transform_updates;
      }
      b[r] -= f * b[col];
      DATAMUNGE_TRY(check_finite(b[r]));
      ++out->work.rhs_updates;
      ++out->work.eliminations;
      DATAMUNGE_TRY(capture(cb, "eliminate", col, r, f, n, a, inv, b, order));
    }
  }
  out->solved = true;
  return DATAMUNGE_OK;
}

/* Copies the validated input and runs the reduction into out (zeroed on failure). */
static datamunge_status run(const double* const* rows, size_t n, const double* b, double cutoff, gj_run* out,
                            capture_buf* cb) {
  memset(out, 0, sizeof *out);
  out->n = n;
  out->cutoff = cutoff;
  double* inv = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (n) {
    out->reduced = (double*)datamunge_alloc(n * n * sizeof(double));
    out->rhs = (double*)datamunge_alloc(n * sizeof(double));
    out->row_order = (size_t*)datamunge_alloc(n * sizeof(size_t));
    inv = (double*)datamunge_alloc(n * n * sizeof(double));
    if (!out->reduced || !out->rhs || !out->row_order || !inv) st = oom();
  }
  if (st == DATAMUNGE_OK) {
    for (size_t i = 0; i < n; ++i) memcpy(out->reduced + i * n, rows[i], n * sizeof(double));
    if (n) memcpy(out->rhs, b, n * sizeof(double));
    st = reduce(out, inv, cb);
  }
  if (st == DATAMUNGE_OK && out->solved && n) {
    out->x = (double*)datamunge_alloc(n * sizeof(double));
    if (!out->x) st = oom();
    else {
      memcpy(out->x, out->rhs, n * sizeof(double));
      out->inverse = inv;
      inv = NULL;
    }
  }
  datamunge_free(inv);
  if (st != DATAMUNGE_OK) datamunge_algorithms_GaussJordanRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_gauss_jordan_solve(const double* const* rows, const size_t* widths, size_t n,
                                                         const double* b, size_t b_size, double cutoff, gj_run* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(rows, widths, n, b, b_size, cutoff));
  size_t ignored = 0;
  DATAMUNGE_TRY(events(n, &ignored));
  return run(rows, n, b, cutoff, out, NULL);
}

datamunge_status datamunge_algorithms_gauss_jordan_trace(const double* const* rows, const size_t* widths, size_t n,
                                                         const double* b, size_t b_size, size_t max_entries,
                                                         double cutoff, gj_trace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(rows, widths, n, b, b_size, cutoff));
  size_t bound = 0;
  DATAMUNGE_TRY(datamunge_algorithms_gauss_jordan_trace_entries(n, &bound));
  if (max_entries && bound > max_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gauss-Jordan whole history quota");
  gj_trace t;
  memset(&t, 0, sizeof t);
  t.n = n;
  datamunge_status st = DATAMUNGE_OK;
  if (n) {
    t.input = (double*)datamunge_alloc(n * n * sizeof(double));
    t.rhs = (double*)datamunge_alloc(n * sizeof(double));
    if (!t.input || !t.rhs) st = oom();
    else {
      for (size_t i = 0; i < n; ++i) memcpy(t.input + i * n, rows[i], n * sizeof(double));
      memcpy(t.rhs, b, n * sizeof(double));
    }
  }
  if (st == DATAMUNGE_OK) {
    size_t sq = 0, n2 = 0;
    st = cells(n, &sq);
    if (st == DATAMUNGE_OK) st = mul(2, n, &n2);
    if (st == DATAMUNGE_OK) st = add(sq, n2, &t.captured_entries);
  }
  if (st == DATAMUNGE_OK) {
    capture_buf cb = {&t, 0};
    st = run(rows, n, b, cutoff, &t.run, &cb);
  }
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_GaussJordanTrace_free(&t);
    return st;
  }
  const size_t stride = 2 * n * n + n;
  for (size_t i = 0; i < t.event_count; ++i) {
    datamunge_algorithms_GaussJordanEvent* e = &t.events[i];
    if (stride) {
      e->matrix = t.snapshot_values + i * stride;
      e->transform = e->matrix + n * n;
      e->rhs = e->transform + n * n;
      e->row_order = t.snapshot_orders + i * n;
    } else {
      e->matrix = e->transform = e->rhs = NULL;
      e->row_order = NULL;
    }
  }
  *out = t;
  return DATAMUNGE_OK;
}

static datamunge_status wide(long double v, long double* out) {
  if (!isfinite(v)) return datamunge_error(DATAMUNGE_OVERFLOW, "Inverse diagnostic arithmetic");
  *out = v;
  return DATAMUNGE_OK;
}

static datamunge_status residuals(const double* const* a, const double* const* v, size_t n,
                                  datamunge_algorithms_InverseResidualSummary* out) {
  for (size_t i = 0; i < n; ++i) {
    long double anorm = 0, vnorm = 0, lerr = 0, rerr = 0;
    for (size_t j = 0; j < n; ++j) {
      DATAMUNGE_TRY(wide(anorm + fabsl((long double)a[i][j]), &anorm));
      DATAMUNGE_TRY(wide(vnorm + fabsl((long double)v[i][j]), &vnorm));
      long double left = 0, right = 0, p = 0;
      for (size_t k = 0; k < n; ++k) {
        DATAMUNGE_TRY(wide((long double)a[i][k] * v[k][j], &p));
        DATAMUNGE_TRY(wide(left + p, &left));
        DATAMUNGE_TRY(wide((long double)v[i][k] * a[k][j], &p));
        DATAMUNGE_TRY(wide(right + p, &right));
      }
      out->left_product[i * n + j] = left;
      out->right_product[i * n + j] = right;
      DATAMUNGE_TRY(wide(left - (i == j ? 1.L : 0.L), &p));
      DATAMUNGE_TRY(wide(lerr + fabsl(p), &lerr));
      DATAMUNGE_TRY(wide(right - (i == j ? 1.L : 0.L), &p));
      DATAMUNGE_TRY(wide(rerr + fabsl(p), &rerr));
    }
    if (out->a_inf < anorm) out->a_inf = anorm;
    if (out->candidate_inf < vnorm) out->candidate_inf = vnorm;
    if (out->left_error_inf < lerr) out->left_error_inf = lerr;
    if (out->right_error_inf < rerr) out->right_error_inf = rerr;
  }
  return wide(out->a_inf * out->candidate_inf, &out->norm_product);
}

datamunge_status datamunge_algorithms_inverse_residual_summary(const double* const* a_rows, const size_t* a_widths,
                                                               size_t a_n, const double* const* v_rows,
                                                               const size_t* v_widths, size_t v_n,
                                                               size_t max_entries,
                                                               datamunge_algorithms_InverseResidualSummary* out) {
  memset(out, 0, sizeof *out);
  if (a_n != v_n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Inverse candidate order");
  DATAMUNGE_TRY(square_check(a_rows, a_widths, a_n));
  DATAMUNGE_TRY(square_check(v_rows, v_widths, v_n));
  const size_t n = a_n;
  if (n > GJ_MAX_VECTOR_F80 || n > GJ_MAX_VECTOR_ROWS)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Inverse product dimensions");
  size_t sq = 0, s = 0, entries = 0;
  DATAMUNGE_TRY(cells(n, &sq));
  DATAMUNGE_TRY(add(n, sq, &s));
  DATAMUNGE_TRY(mul(2, s, &entries));
  if (max_entries && entries > max_entries) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Inverse product quota");
  datamunge_algorithms_InverseResidualSummary r;
  memset(&r, 0, sizeof r);
  r.n = n;
  if (n) {
    r.left_product = (long double*)datamunge_alloc(sq * sizeof(long double));
    r.right_product = (long double*)datamunge_alloc(sq * sizeof(long double));
    if (!r.left_product || !r.right_product) {
      datamunge_algorithms_InverseResidualSummary_free(&r);
      return oom();
    }
  }
  const datamunge_status st = residuals(a_rows, v_rows, n, &r);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_InverseResidualSummary_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}
