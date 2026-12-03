/** @file gram_schmidt.c
 *  @brief Modified Gram-Schmidt with optional floating-state capture (gram_schmidt.h). */
#include <datamunge/algorithms/gram_schmidt.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gram-Schmidt count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status multiply(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gram-Schmidt count product overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Gram-Schmidt: out of memory"); }

/* Returns p grown to hold at least need elements of size elem (p itself when large enough), or
 * NULL on failure (p is then left allocated). */
static void* grow_to(void* p, size_t* cap, size_t need, size_t elem) {
  size_t nc;
  void* q;
  if (need <= *cap) return p;
  nc = *cap ? *cap : 8;
  while (nc < need) {
    if (nc > SIZE_MAX / 2) return NULL;
    nc *= 2;
  }
  if (nc > SIZE_MAX / elem) return NULL;
  q = datamunge_realloc(p, nc * elem);
  if (q) *cap = nc;
  return q;
}

#define GROW(ptr, cap, need, ok)                                    \
  do {                                                              \
    void* grow_q_ = grow_to((ptr), &(cap), (need), sizeof(*(ptr))); \
    if (grow_q_)                                                    \
      (ptr) = grow_q_;                                              \
    else                                                            \
      (ok) = 0;                                                     \
  } while (0)

static datamunge_status validate(const double* const* v, const size_t* sizes, size_t count,
                                 const datamunge_algorithms_GramSchmidtOptions* o, size_t* dim) {
  const size_t d = count == 0 ? 0 : sizes[0];
  size_t r, i, n = 0, m = 0;
  for (r = 0; r < count; ++r) {
    if (sizes[r] != d) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gram-Schmidt needs equal row widths");
    for (i = 0; i < d; ++i)
      if (!isfinite(v[r][i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gram-Schmidt needs finite inputs");
  }
  if (!isfinite(o->tolerance) || o->tolerance < 0 || (o->passes != 1 && o->passes != 2))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gram-Schmidt tolerance/passes invalid");
  DATAMUNGE_TRY(multiply(count, d, &m));
  DATAMUNGE_TRY(add(count, m, &n));
  if (o->max_input_entries && n > o->max_input_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gram-Schmidt complete input quota");
  *dim = d;
  return DATAMUNGE_OK;
}

static datamunge_status admit(datamunge_algorithms_GramSchmidtTrace* t, size_t count, size_t cap) {
  size_t n = 0;
  DATAMUNGE_TRY(add(t->captured_entries, count, &n));
  if (cap && n > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gram-Schmidt floating-state quota");
  t->captured_entries = n;
  return DATAMUNGE_OK;
}

static datamunge_status dot(const double* a, const double* b, size_t d, datamunge_algorithms_GramSchmidtWork* w,
                            double* out) {
  double s = 0;
  size_t i;
  DATAMUNGE_TRY(add(w->dot_products, 1, &w->dot_products));
  DATAMUNGE_TRY(add(w->dot_terms, d, &w->dot_terms));
  for (i = 0; i < d; ++i) s += a[i] * b[i];
  if (!isfinite(s)) return datamunge_error(DATAMUNGE_OVERFLOW, "Gram-Schmidt dot became nonfinite");
  *out = s;
  return DATAMUNGE_OK;
}

typedef struct caps {
  size_t basis, ids, proj, proj_values, rows, row_values;
} caps;

static datamunge_status execute(const double* const* v, const size_t* sizes, size_t count,
                                datamunge_algorithms_GramSchmidtOptions o, datamunge_algorithms_GramSchmidtRun* run,
                                datamunge_algorithms_GramSchmidtTrace* trace) {
  size_t d = 0, j;
  double* u = NULL;
  caps c;
  datamunge_status st = DATAMUNGE_OK;
  datamunge_algorithms_GramSchmidtWork* w = &run->work;
  memset(&c, 0, sizeof(c));
  DATAMUNGE_TRY(validate(v, sizes, count, &o, &d));
  w->rows = count;
  w->dimension = d;
  if (d) {
    u = (double*)datamunge_alloc(d * sizeof(double));
    if (!u) return nomem();
  }
  for (j = 0; j < count; ++j) {
    unsigned pass;
    double self = 0, norm;
    int accepted;
    if (d) memcpy(u, v[j], d * sizeof(double));
    for (pass = 0; pass < o.passes; ++pass) {
      size_t k;
      for (k = 0; k < run->basis_rows; ++k) {
        const double* b = run->basis + k * d;
        double coefficient = 0;
        size_t i;
        datamunge_algorithms_GramSchmidtProjection* p = NULL;
        if (trace) {
          size_t two_d = 0, units = 0;
          if ((st = multiply(2, d, &two_d)) != DATAMUNGE_OK || (st = add(1, two_d, &units)) != DATAMUNGE_OK ||
              (st = admit(trace, units, o.max_trace_entries)) != DATAMUNGE_OK)
            goto done;
          int ok = 1;
          GROW(trace->projections, c.proj, trace->projection_count + 1, ok);
          if (ok) GROW(trace->projection_values, c.proj_values, (trace->projection_count + 1) * 2 * d + 1, ok);
          if (!ok) {
            st = nomem();
            goto done;
          }
          p = &trace->projections[trace->projection_count];
          p->input_row = j;
          p->basis_row = k;
          p->pass = pass;
          if (d) memcpy(trace->projection_values + trace->projection_count * 2 * d, u, d * sizeof(double));
        }
        if ((st = dot(u, b, d, w, &coefficient)) != DATAMUNGE_OK) goto done;
        if ((st = add(w->projections, 1, &w->projections)) != DATAMUNGE_OK) goto done;
        if ((st = add(w->update_terms, d, &w->update_terms)) != DATAMUNGE_OK) goto done;
        for (i = 0; i < d; ++i) {
          u[i] -= coefficient * b[i];
          if (!isfinite(u[i])) {
            st = datamunge_error(DATAMUNGE_OVERFLOW, "Gram-Schmidt update became nonfinite");
            goto done;
          }
        }
        if (trace) {
          p->coefficient = coefficient;
          if (d) memcpy(trace->projection_values + trace->projection_count * 2 * d + d, u, d * sizeof(double));
          ++trace->projection_count;
        }
      }
    }
    if (trace) {
      size_t units = 0;
      if ((st = add(1, d, &units)) != DATAMUNGE_OK || (st = admit(trace, units, o.max_trace_entries)) != DATAMUNGE_OK)
        goto done;
    }
    if ((st = dot(u, u, d, w, &self)) != DATAMUNGE_OK) goto done;
    norm = sqrt(self);
    accepted = norm > o.tolerance;
    if (trace) {
      datamunge_algorithms_GramSchmidtRow* r;
      size_t ar = 0;
      int ok = 1;
      GROW(trace->rows, c.rows, trace->row_count + 1, ok);
      if (ok) GROW(trace->row_residuals, c.row_values, (trace->row_count + 1) * d + 1, ok);
      if (!ok) {
        st = nomem();
        goto done;
      }
      if ((st = add(run->basis_rows, accepted ? 1 : 0, &ar)) != DATAMUNGE_OK) goto done;
      r = &trace->rows[trace->row_count];
      r->input_row = j;
      r->norm = norm;
      r->accepted = accepted;
      r->accepted_rows = ar;
      if (d) memcpy(trace->row_residuals + trace->row_count * d, u, d * sizeof(double));
      ++trace->row_count;
    }
    if (accepted) {
      size_t i;
      if ((st = add(w->divisions, d, &w->divisions)) != DATAMUNGE_OK) goto done;
      for (i = 0; i < d; ++i) u[i] /= norm;
      int ok = 1;
      GROW(run->basis, c.basis, (run->basis_rows + 1) * d + 1, ok);
      if (ok) GROW(run->input_rows, c.ids, run->basis_rows + 1, ok);
      if (!ok) {
        st = nomem();
        goto done;
      }
      if (d) memcpy(run->basis + run->basis_rows * d, u, d * sizeof(double));
      run->input_rows[run->basis_rows] = j;
      ++run->basis_rows;
    }
  }
done:
  datamunge_free(u);
  return st;
}

datamunge_status datamunge_algorithms_gram_schmidt_run(const double* const* rows, const size_t* row_sizes,
                                                       size_t count, datamunge_algorithms_GramSchmidtOptions options,
                                                       datamunge_algorithms_GramSchmidtRun* out) {
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  st = execute(rows, row_sizes, count, options, out, NULL);
  if (st != DATAMUNGE_OK) datamunge_algorithms_GramSchmidtRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_gram_schmidt_trace(const double* const* rows, const size_t* row_sizes,
                                                         size_t count, datamunge_algorithms_GramSchmidtOptions options,
                                                         datamunge_algorithms_GramSchmidtTrace* out) {
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  st = execute(rows, row_sizes, count, options, &out->run, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_GramSchmidtTrace_free(out);
  return st;
}

void datamunge_algorithms_GramSchmidtRun_free(datamunge_algorithms_GramSchmidtRun* run) {
  if (!run) return;
  datamunge_free(run->basis);
  datamunge_free(run->input_rows);
  memset(run, 0, sizeof(*run));
}

void datamunge_algorithms_GramSchmidtTrace_free(datamunge_algorithms_GramSchmidtTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_GramSchmidtRun_free(&trace->run);
  datamunge_free(trace->projections);
  datamunge_free(trace->projection_values);
  datamunge_free(trace->rows);
  datamunge_free(trace->row_residuals);
  memset(trace, 0, sizeof(*trace));
}
