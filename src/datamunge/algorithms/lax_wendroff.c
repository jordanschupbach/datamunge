/** @file lax_wendroff.c
 *  @brief Checked periodic stencil producer with copy/general/widened paths and capture (see lax_wendroff.h). */
#include <datamunge/algorithms/lax_wendroff.h>
#include <datamunge/base/alloc.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Checked addition. */
static datamunge_status lw_add(size_t* count, size_t amount) {
  if (amount > SIZE_MAX - *count) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Lax-Wendroff count overflow");
  *count += amount;
  return DATAMUNGE_OK;
}

/** @brief Requires a finite widened value. */
static datamunge_status lw_wide(long double value, long double* out) {
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_OVERFLOW, "Lax-Wendroff nonfinite widened arithmetic");
  *out = value;
  return DATAMUNGE_OK;
}

/** @brief Finite widened value rounded to a double in range. */
static datamunge_status lw_double(long double value, double* out) {
  DATAMUNGE_TRY(lw_wide(value, &value));
  if (fabsl(value) > DBL_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "Lax-Wendroff double range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/** @brief Validates inputs; @p nu receives the Courant number. */
static datamunge_status lw_validate(const double* u0, size_t n, double a, double dx, double dt, int steps,
                                    bool allow_unstable, double* nu) {
  if (n == 0 || !isfinite(a) || !isfinite(dx) || dx <= 0 || !isfinite(dt) || dt < 0 || steps < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lax-Wendroff shape/parameters");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(u0[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lax-Wendroff finite grid");
  if (n > SIZE_MAX / 3 || (size_t)steps > SIZE_MAX / (3 * n))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Lax-Wendroff complete work geometry");
  const double product = a * dt, ordinary = product / dx;
  if (isfinite(product) && isfinite(ordinary)) {
    *nu = ordinary;
  } else {
    DATAMUNGE_TRY(lw_double((long double)a * dt / dx, nu));
  }
  if (!allow_unstable && fabs(*nu) > 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lax-Wendroff requires abs(Courant)<=1");
  return DATAMUNGE_OK;
}

/** @brief Widened diagnostics of one state. */
static datamunge_status lw_observe(const double* u, size_t n, size_t completed, double dx, double dt,
                                   datamunge_algorithms_LaxWendroffWork* work,
                                   datamunge_algorithms_LaxWendroffState* out) {
  memset(out, 0, sizeof *out);
  out->completed_steps = completed;
  DATAMUNGE_TRY(lw_wide((long double)completed * dt, &out->time));
  out->minimum = out->maximum = u[0];
  long double sum = 0, squares = 0;
  for (size_t i = 0; i < n; ++i) {
    const double value = u[i];
    DATAMUNGE_TRY(lw_wide(sum + value, &sum));
    DATAMUNGE_TRY(lw_wide(squares + (long double)value * value, &squares));
    if (value < out->minimum) out->minimum = value;
    if (out->maximum < value) out->maximum = value;
    DATAMUNGE_TRY(lw_add(&work->diagnostics_cells, 1));
  }
  DATAMUNGE_TRY(lw_wide(sum * dx, &out->mass));
  long double sq = 0;
  DATAMUNGE_TRY(lw_wide(squares * dx, &sq));
  out->l2_norm = sqrtl(sq);
  return DATAMUNGE_OK;
}

/** @brief The producer; @p t (preallocated) records states, diagnostics and cells when non-NULL. */
static datamunge_status lw_run(const double* u0, size_t n, double a, double dx, double dt, int steps,
                               bool allow_unstable, double nu, datamunge_algorithms_LaxWendroffTrace* t,
                               double* u, double* next, datamunge_algorithms_LaxWendroffAnalysis* out) {
  out->courant = nu;
  out->allow_unstable = allow_unstable;
  datamunge_algorithms_LaxWendroffWork* w = &out->work;
  memcpy(u, u0, n * sizeof(double));
  if (t) {
    t->speed = a;
    t->spacing = dx;
    t->timestep = dt;
    memcpy(t->states, u, n * sizeof(double));
    t->state_count = 1;
    DATAMUNGE_TRY(lw_observe(u, n, 0, dx, dt, w, &t->diagnostics[0]));
  }
  for (int step = 0; step < steps; ++step) {
    for (size_t j = 0; j < n; ++j) {
      const size_t li = j ? j - 1 : n - 1, ri = j + 1 == n ? 0 : j + 1;
      const double left = u[li], center = u[j], right = u[ri];
      DATAMUNGE_TRY(lw_add(&w->stencil_reads, 3));
      datamunge_algorithms_LaxWendroffCell cell;
      memset(&cell, 0, sizeof cell);
      cell.step = (size_t)step;
      cell.index = j;
      cell.left_index = li;
      cell.right_index = ri;
      cell.left = left;
      cell.center = center;
      cell.right = right;
      cell.kind = DATAMUNGE_ALGORITHMS_LAX_WENDROFF_GENERAL;
      if (nu == 0) {
        cell.kind = DATAMUNGE_ALGORITHMS_LAX_WENDROFF_COPY_CENTER;
        cell.value = center;
        DATAMUNGE_TRY(lw_add(&w->exact_copies, 1));
      } else if (nu == 1 || nu == -1) {
        cell.kind = nu == 1 ? DATAMUNGE_ALGORITHMS_LAX_WENDROFF_SHIFT_RIGHT : DATAMUNGE_ALGORITHMS_LAX_WENDROFF_SHIFT_LEFT;
        cell.value = nu == 1 ? left : right;
        DATAMUNGE_TRY(lw_add(&w->exact_copies, 1));
      } else {
        const double first_difference = right - left, twice_center = 2. * center,
                     second_difference = right - twice_center + left, first = .5 * nu * first_difference,
                     second = .5 * nu * nu * second_difference, value = center - first + second;
        DATAMUNGE_TRY(lw_add(&w->general_updates, 1));
        if (isfinite(first_difference) && isfinite(twice_center) && isfinite(second_difference) && isfinite(first) &&
            isfinite(second) && isfinite(value)) {
          cell.advective_term = first;
          cell.diffusive_term = second;
          cell.value = value;
        } else {
          cell.widened = true;
          DATAMUNGE_TRY(lw_wide(.5L * nu * ((long double)right - left), &cell.advective_term));
          DATAMUNGE_TRY(lw_wide(.5L * nu * nu * ((long double)right - 2.L * center + left), &cell.diffusive_term));
          DATAMUNGE_TRY(lw_double((long double)center - cell.advective_term + cell.diffusive_term, &cell.value));
          DATAMUNGE_TRY(lw_add(&w->widened_updates, 1));
        }
      }
      next[j] = cell.value;
      DATAMUNGE_TRY(lw_add(&w->cell_updates, 1));
      if (t) t->cells[t->cell_count++] = cell;
    }
    double* swap = u;
    u = next;
    next = swap;
    DATAMUNGE_TRY(lw_add(&w->steps, 1));
    if (t) {
      memcpy(t->states + t->state_count * n, u, n * sizeof(double));
      DATAMUNGE_TRY(lw_observe(u, n, (size_t)step + 1, dx, dt, w, &t->diagnostics[t->state_count]));
      ++t->state_count;
    }
  }
  memcpy(out->values, u, n * sizeof(double));
  out->value_count = n;
  return DATAMUNGE_OK;
}

/** @brief Allocates the grid and scratch, then runs. */
static datamunge_status lw_execute(const double* u0, size_t n, double a, double dx, double dt, int steps,
                                   bool allow_unstable, double nu, datamunge_algorithms_LaxWendroffTrace* t,
                                   datamunge_algorithms_LaxWendroffAnalysis* out) {
  if (n > (size_t)PTRDIFF_MAX / (3 * sizeof(double))) return DATAMUNGE_NO_MEMORY;
  out->values = datamunge_alloc(n * sizeof(double));
  double* scratch = datamunge_alloc(2 * n * sizeof(double));
  datamunge_status st = DATAMUNGE_NO_MEMORY;
  if (out->values && scratch) st = lw_run(u0, n, a, dx, dt, steps, allow_unstable, nu, t, scratch, scratch + n, out);
  datamunge_free(scratch);
  return st;
}

datamunge_status datamunge_algorithms_lax_wendroff_amplification(double courant, double angle, double* re,
                                                                double* im) {
  if (!isfinite(courant) || !isfinite(angle))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lax-Wendroff finite symbol inputs");
  const long double nu = courant;
  DATAMUNGE_TRY(lw_double(1 + nu * nu * (cos(angle) - 1.L), re));
  DATAMUNGE_TRY(lw_double(-nu * sin(angle), im));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_lax_wendroff_analyze(const double* u0, size_t n, double a, double dx, double dt,
                                                          int nsteps, bool allow_unstable,
                                                          datamunge_algorithms_LaxWendroffAnalysis* out) {
  memset(out, 0, sizeof *out);
  double nu = 0;
  DATAMUNGE_TRY(lw_validate(u0, n, a, dx, dt, nsteps, allow_unstable, &nu));
  const datamunge_status st = lw_execute(u0, n, a, dx, dt, nsteps, allow_unstable, nu, NULL, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_LaxWendroffAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_lax_wendroff_advection(const double* u0, size_t n, double a, double dx, double dt,
                                                            int nsteps, double* out) {
  datamunge_algorithms_LaxWendroffAnalysis r;
  DATAMUNGE_TRY(datamunge_algorithms_lax_wendroff_analyze(u0, n, a, dx, dt, nsteps, false, &r));
  memcpy(out, r.values, n * sizeof(double));
  datamunge_algorithms_LaxWendroffAnalysis_free(&r);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_lax_wendroff_trace(const double* u0, size_t n, double a, double dx, double dt,
                                                        int nsteps, bool allow_unstable, size_t max_entries,
                                                        datamunge_algorithms_LaxWendroffTrace* out) {
  memset(out, 0, sizeof *out);
  out->spacing = 1;
  double nu = 0;
  DATAMUNGE_TRY(lw_validate(u0, n, a, dx, dt, nsteps, allow_unstable, &nu));
  size_t initial = n;
  DATAMUNGE_TRY(lw_add(&initial, 1));
  size_t per = n;
  DATAMUNGE_TRY(lw_add(&per, n));
  DATAMUNGE_TRY(lw_add(&per, 1));
  const size_t steps = (size_t)nsteps;
  if (steps > SIZE_MAX / per) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Lax-Wendroff capture geometry");
  size_t capture = initial;
  DATAMUNGE_TRY(lw_add(&capture, steps * per));
  if (max_entries && capture > max_entries) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Lax-Wendroff trace quota");
  const size_t states = steps + 1;
  if (states > (size_t)PTRDIFF_MAX / sizeof(double) / n || steps > (size_t)PTRDIFF_MAX / sizeof *out->cells / n)
    return DATAMUNGE_NO_MEMORY;
  out->states = datamunge_alloc(states * n * sizeof(double));
  out->diagnostics = datamunge_alloc(states * sizeof *out->diagnostics);
  out->cells = datamunge_alloc(steps ? steps * n * sizeof *out->cells : 1);
  datamunge_status st = DATAMUNGE_NO_MEMORY;
  if (out->states && out->diagnostics && out->cells)
    st = lw_execute(u0, n, a, dx, dt, nsteps, allow_unstable, nu, out, &out->analysis);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_LaxWendroffTrace_free(out);
    return st;
  }
  out->captured_entries = capture;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_LaxWendroffAnalysis_free(datamunge_algorithms_LaxWendroffAnalysis* analysis) {
  if (!analysis) return;
  datamunge_free(analysis->values);
  memset(analysis, 0, sizeof *analysis);
}

void datamunge_algorithms_LaxWendroffTrace_free(datamunge_algorithms_LaxWendroffTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_LaxWendroffAnalysis_free(&trace->analysis);
  datamunge_free(trace->states);
  datamunge_free(trace->diagnostics);
  datamunge_free(trace->cells);
  memset(trace, 0, sizeof *trace);
}
