/** @file sor.c
 *  @brief One checked forward relaxed producer with independently recomputed residuals (see sor.h).
 */
#include <datamunge/algorithms/sor.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "SOR: out of memory"); }

datamunge_algorithms_SOROptions datamunge_algorithms_SOROptions_default(void) {
  datamunge_algorithms_SOROptions o = {1, 1000, 1e-10, 1000000, 200000000, 1000000};
  return o;
}

void datamunge_algorithms_SORRun_free(datamunge_algorithms_SORRun* r) {
  if (!r) return;
  datamunge_free(r->x);
  datamunge_free(r->sweep_iterations);
  datamunge_free(r->sweep_residuals);
  datamunge_free(r->sweep_x);
  memset(r, 0, sizeof *r);
}

/* Converts finite widened arithmetic to a representable double. */
static datamunge_status narrow(long double x, double* out) {
  if (!isfinite(x) || fabsl(x) > (long double)DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "SOR: arithmetic range");
  *out = (double)x;
  return DATAMUNGE_OK;
}

typedef struct state {
  const double* const* A;
  size_t n;
  const double* b;
  const datamunge_algorithms_SOROptions* o;
  size_t visits;
  datamunge_algorithms_SORRun* r;
} state;

/* Counts one coefficient visit before overflow. */
static datamunge_status visit(state* s, size_t* counter) {
  if (s->visits == SIZE_MAX || *counter == SIZE_MAX ||
      (s->o->max_coefficient_visits && s->visits >= s->o->max_coefficient_visits))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SOR: coefficient visits");
  ++s->visits;
  ++*counter;
  return DATAMUNGE_OK;
}

/* Recomputes the widened Euclidean residual of the current iterate. */
static datamunge_status residual(state* s, double* out) {
  long double norm = 0;
  for (size_t i = 0; i < s->n; ++i) {
    long double value = -(long double)s->b[i];
    for (size_t j = 0; j < s->n; ++j) {
      DATAMUNGE_TRY(visit(s, &s->r->residual_products));
      value += (long double)s->A[i][j] * s->r->x[j];
    }
    norm = hypotl(norm, value);
  }
  return narrow(norm, out);
}

/* Appends one captured sweep, growing the history arrays geometrically. */
static datamunge_status record(datamunge_algorithms_SORRun* r, size_t* capacity) {
  if (r->sweep_count == *capacity) {
    const size_t cap = *capacity ? 2 * *capacity : 8;
    if (cap < *capacity || (r->n && cap > SIZE_MAX / sizeof(double) / r->n)) return no_memory();
    int* it = datamunge_realloc(r->sweep_iterations, cap * sizeof *it);
    if (!it) return no_memory();
    r->sweep_iterations = it;
    double* res = datamunge_realloc(r->sweep_residuals, cap * sizeof *res);
    if (!res) return no_memory();
    r->sweep_residuals = res;
    double* xs = datamunge_realloc(r->sweep_x, (r->n ? cap * r->n : 1) * sizeof *xs);
    if (!xs) return no_memory();
    r->sweep_x = xs;
    *capacity = cap;
  }
  r->sweep_iterations[r->sweep_count] = r->iterations;
  r->sweep_residuals[r->sweep_count] = r->residual;
  if (r->n) memcpy(r->sweep_x + r->sweep_count * r->n, r->x, r->n * sizeof *r->x);
  ++r->sweep_count;
  return DATAMUNGE_OK;
}

static datamunge_status run(const double* const* A, const size_t* widths, size_t n, const double* b, size_t b_size,
                            const datamunge_algorithms_SOROptions* o, bool capture, datamunge_algorithms_SORRun* r) {
  if (b_size != n || !isfinite(o->omega) || o->omega <= 0 || o->omega >= 2 || o->max_iterations < 0 ||
      !isfinite(o->tolerance) || o->tolerance < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SOR: shape/controls");
  if (n && n > SIZE_MAX / n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SOR: cells capacity");
  if (o->max_cells && n * n > o->max_cells) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SOR: matrix policy");
  for (size_t i = 0; i < n; ++i) {
    if (widths[i] != n || !isfinite(b[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SOR: shape/RHS");
    for (size_t j = 0; j < n; ++j)
      if (!isfinite(A[i][j])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SOR: finite matrix");
    if (A[i][i] == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SOR: diagonal");
  }
  r->n = n;
  r->x = datamunge_calloc(n, sizeof *r->x);
  if (!r->x) return no_memory();
  state s = {A, n, b, o, 0, r};
  size_t retained = 0, capacity = 0;
  DATAMUNGE_TRY(residual(&s, &r->residual));
  r->initial_residual = r->residual;
  r->converged = r->residual <= o->tolerance;
  for (int it = 0; it < o->max_iterations && !r->converged; ++it) {
    for (size_t i = 0; i < n; ++i) {
      long double value = b[i];
      for (size_t j = 0; j < n; ++j)
        if (j != i) {
          DATAMUNGE_TRY(visit(&s, &r->off_diagonal_visits));
          value -= (long double)A[i][j] * r->x[j];
        }
      const long double candidate = value / A[i][i];
      DATAMUNGE_TRY(narrow((1 - (long double)o->omega) * r->x[i] + (long double)o->omega * candidate, &r->x[i]));
      if (r->coordinate_updates == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SOR: update capacity");
      ++r->coordinate_updates;
    }
    r->iterations = it + 1;
    DATAMUNGE_TRY(residual(&s, &r->residual));
    r->converged = r->residual <= o->tolerance;
    if (capture) {
      if (n == SIZE_MAX || retained > SIZE_MAX - n - 1)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SOR: history capacity");
      retained += n + 1;
      if (o->max_history_values && retained > o->max_history_values)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SOR: history");
      DATAMUNGE_TRY(record(r, &capacity));
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_sor_run(const double* const* rows, const size_t* widths, size_t n,
                                              const double* b, size_t b_size,
                                              const datamunge_algorithms_SOROptions* options, bool capture,
                                              datamunge_algorithms_SORRun* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status st = run(rows, widths, n, b, b_size, options, capture, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_SORRun_free(out);
  return st;
}
