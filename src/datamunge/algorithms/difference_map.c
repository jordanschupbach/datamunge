/** @file difference_map.c
 *  @brief Checked difference-map execution, histories and elementary projections (see difference_map.h). */
#include <datamunge/algorithms/difference_map.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_difference_projection_fn dm_fn;

/** @brief Rejects a nonfinite entry. */
static datamunge_status dm_finite(const double* v, size_t n, const char* who) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(v[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: nonfinite vector", who);
  return DATAMUNGE_OK;
}

/** @brief A finite computed value. */
static datamunge_status dm_computed(double value, double* out) {
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_OVERFLOW, "difference_map: nonfinite computed arithmetic");
  *out = value;
  return DATAMUNGE_OK;
}

/** @brief Calls a projection and validates its output. */
static datamunge_status dm_project(dm_fn f, void* user, const double* x, size_t n, double* out, const char* who) {
  size_t got = n;
  DATAMUNGE_TRY(f(user, x, n, out, &got));
  if (got != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: projection dimension mismatch", who);
  return dm_finite(out, n, who);
}

datamunge_status datamunge_algorithms_difference_map_history_cost(size_t dimension, size_t* out) {
  if (dimension > (SIZE_MAX - 1) / 8) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "difference_map: history cost overflow");
  *out = 1 + 8 * dimension;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_DifferenceMapResult_free(datamunge_algorithms_DifferenceMapResult* result) {
  if (!result) return;
  datamunge_free(result->solution);
  memset(result, 0, sizeof *result);
}

void datamunge_algorithms_DifferenceMapTrace_free(datamunge_algorithms_DifferenceMapTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_DifferenceMapResult_free(&trace->result);
  datamunge_free(trace->initial);
  datamunge_free(trace->final_iterate);
  for (size_t i = 0; i < trace->step_count; ++i) datamunge_free(trace->steps[i].vectors);
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}

/** @brief Allocates @p n doubles (at least one). */
static double* dm_doubles(size_t n) {
  if (n > (size_t)PTRDIFF_MAX / sizeof(double)) return NULL;
  return datamunge_alloc((n ? n : 1) * sizeof(double));
}

/** @brief The shared kernel; @p trace records history when non-NULL. */
static datamunge_status dm_run(dm_fn a, void* ua, dm_fn b, void* ub, const double* x0, size_t n, double beta, int max_iter,
                               double tol, datamunge_algorithms_DifferenceMapTrace* trace, size_t max_history,
                               datamunge_algorithms_DifferenceMapResult* result) {
  if (!a || !b || !isfinite(beta) || beta == 0 || max_iter < 0 || !isfinite(tol) || tol < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "difference_map: empty projection or invalid controls");
  DATAMUNGE_TRY(dm_finite(x0, n, "initial state"));
  double inverse = 0;
  DATAMUNGE_TRY(dm_computed(1.0 / beta, &inverse));
  size_t cost = 0;
  if (trace && max_iter > 0) DATAMUNGE_TRY(datamunge_algorithms_difference_map_history_cost(n, &cost));
  datamunge_algorithms_DifferenceMapWork work;
  memset(&work, 0, sizeof work);
  double* x = dm_doubles(n);
  double* scratch = trace ? NULL : dm_doubles(8 * n);
  result->solution = dm_doubles(n);
  if (!x || (!trace && !scratch) || !result->solution) {
    datamunge_free(x);
    datamunge_free(scratch);
    return DATAMUNGE_NO_MEMORY;
  }
  if (n) memcpy(x, x0, n * sizeof(double));
  datamunge_status s = DATAMUNGE_OK;
  size_t step_cap = 0;
  if (trace) {
    trace->dimension = n;
    trace->initial = dm_doubles(n);
    if (!trace->initial) s = DATAMUNGE_NO_MEMORY;
    else if (n) memcpy(trace->initial, x0, n * sizeof(double));
    trace->beta = beta;
    trace->tolerance = tol;
    trace->max_iterations = max_iter;
  }
  if (s == DATAMUNGE_OK && max_iter == 0) {
    ++work.projection_b_calls;
    s = dm_project(b, ub, x, n, result->solution, "B(x0)");
    if (s == DATAMUNGE_OK) result->solution_size = n;
  }
  for (int it = 0; it < max_iter && s == DATAMUNGE_OK; ++it) {
    if (n > SIZE_MAX - work.coordinate_updates || work.projection_a_calls > SIZE_MAX - 2 || work.projection_b_calls > SIZE_MAX - 2) {
      s = datamunge_error(DATAMUNGE_LENGTH_ERROR, "difference_map: actual work overflow");
      break;
    }
    if (trace && (cost > SIZE_MAX - work.history_entries ||
                  (max_history && (work.history_entries > max_history || cost > max_history - work.history_entries)))) {
      s = datamunge_error(DATAMUNGE_LENGTH_ERROR, "difference_map: actual history cap or capacity");
      break;
    }
    double* block = scratch;
    if (trace) {
      block = dm_doubles(8 * n);
      if (!block) {
        s = DATAMUNGE_NO_MEMORY;
        break;
      }
    }
    double *xb = block, *pa = block + n, *pb = block + 2 * n, *fa = block + 3 * n, *fb = block + 4 * n, *ea = block + 5 * n,
           *eb = block + 6 * n, *xa = block + 7 * n;
    double gap_norm = 0, step_norm = 0;
    if (trace && n) memcpy(xb, x, n * sizeof(double));
    ++work.projection_a_calls;
    s = dm_project(a, ua, x, n, pa, "A(x)");
    if (s == DATAMUNGE_OK) {
      ++work.projection_b_calls;
      s = dm_project(b, ub, x, n, pb, "B(x)");
    }
    for (size_t i = 0; i < n && s == DATAMUNGE_OK; ++i) {
      s = dm_computed((1 - inverse) * pa[i] + inverse * x[i], &fa[i]);
      if (s == DATAMUNGE_OK) s = dm_computed((1 + inverse) * pb[i] - inverse * x[i], &fb[i]);
    }
    if (s == DATAMUNGE_OK) {
      ++work.projection_a_calls;
      s = dm_project(a, ua, fb, n, ea, "A(f_B)");
    }
    if (s == DATAMUNGE_OK) {
      ++work.projection_b_calls;
      s = dm_project(b, ub, fa, n, eb, "B(f_A)");
    }
    if (s == DATAMUNGE_OK && n) memcpy(xa, x, n * sizeof(double));
    for (size_t i = 0; i < n && s == DATAMUNGE_OK; ++i) {
      double gap = 0, delta = 0;
      s = dm_computed(ea[i] - eb[i], &gap);
      if (s == DATAMUNGE_OK) s = dm_computed(beta * gap, &delta);
      if (s == DATAMUNGE_OK) s = dm_computed(x[i] + delta, &xa[i]);
      if (s == DATAMUNGE_OK) s = dm_computed(hypot(gap_norm, gap), &gap_norm);
      if (s == DATAMUNGE_OK) s = dm_computed(hypot(step_norm, delta), &step_norm);
    }
    if (s != DATAMUNGE_OK) {
      if (trace) datamunge_free(block);
      break;
    }
    work.coordinate_updates += n;
    if (n) {
      memcpy(x, xa, n * sizeof(double));
      memcpy(result->solution, eb, n * sizeof(double));
    }
    result->solution_size = n;
    result->iterations = it + 1;
    result->residual = step_norm;
    result->converged = step_norm < tol;
    if (trace) {
      work.history_entries += cost;
      if (trace->step_count == step_cap) {
        const size_t next = step_cap ? 2 * step_cap : 8;
        datamunge_algorithms_DifferenceMapStep* p = datamunge_realloc(trace->steps, next * sizeof *p);
        if (!p) {
          datamunge_free(block);
          s = DATAMUNGE_NO_MEMORY;
          break;
        }
        trace->steps = p;
        step_cap = next;
      }
      datamunge_algorithms_DifferenceMapStep* st = &trace->steps[trace->step_count++];
      st->iteration = it + 1;
      st->vectors = block;
      st->step_norm = step_norm;
      st->gap_norm = gap_norm;
    }
    if (result->converged) break;
  }
  datamunge_free(scratch);
  if (s != DATAMUNGE_OK) {
    datamunge_free(x);
    return s;
  }
  if (trace) {
    trace->final_iterate = x;
    trace->work = work;
    trace->stop = result->converged ? DATAMUNGE_ALGORITHMS_DIFFERENCE_MAP_STEP_TOLERANCE
                                    : DATAMUNGE_ALGORITHMS_DIFFERENCE_MAP_ITERATION_LIMIT;
  } else datamunge_free(x);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_difference_map(dm_fn proj_a, void* user_a, dm_fn proj_b, void* user_b, const double* x0,
                                                     size_t n, double beta, int max_iter, double tol,
                                                     datamunge_algorithms_DifferenceMapResult* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status s = dm_run(proj_a, user_a, proj_b, user_b, x0, n, beta, max_iter, tol, NULL, 0, out);
  if (s != DATAMUNGE_OK) datamunge_algorithms_DifferenceMapResult_free(out);
  return s;
}

datamunge_status datamunge_algorithms_difference_map_trace(dm_fn proj_a, void* user_a, dm_fn proj_b, void* user_b,
                                                           const double* x0, size_t n, double beta, int max_iter, double tol,
                                                           size_t max_history_entries,
                                                           datamunge_algorithms_DifferenceMapTrace* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status s =
      dm_run(proj_a, user_a, proj_b, user_b, x0, n, beta, max_iter, tol, out, max_history_entries, &out->result);
  if (s != DATAMUNGE_OK) datamunge_algorithms_DifferenceMapTrace_free(out);
  return s;
}

/** @brief Narrows a finite long double. */
static datamunge_status dm_narrow(long double value, double* out) {
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_OVERFLOW, "projection: nonfinite wide arithmetic");
  return dm_computed((double)value, out);
}

datamunge_status datamunge_algorithms_project_affine_hyperplane(const double* point, size_t n, const double* normal,
                                                                size_t normal_size, double offset, double* out) {
  if (!n || !isfinite(offset))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "project_affine_hyperplane: empty dimension or nonfinite offset");
  DATAMUNGE_TRY(dm_finite(point, n, "point"));
  if (normal_size != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normal: projection dimension mismatch");
  DATAMUNGE_TRY(dm_finite(normal, n, "normal"));
  double scale = 0;
  for (size_t i = 0; i < n; ++i) {
    const double v = fabs(normal[i]);
    if (scale < v) scale = v;
  }
  if (scale == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "project_affine_hyperplane: zero normal");
  long double dot = 0, squared = 0;
  for (size_t i = 0; i < n; ++i) {
    const long double u = (long double)normal[i] / scale;
    dot += u * point[i];
    squared += u * u;
  }
  const long double factor = (dot - (long double)offset / scale) / squared;
  if (!isfinite(factor)) return datamunge_error(DATAMUNGE_OVERFLOW, "project_affine_hyperplane: nonfinite factor");
  for (size_t i = 0; i < n; ++i) DATAMUNGE_TRY(dm_narrow((long double)point[i] - factor * ((long double)normal[i] / scale), &out[i]));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_project_finite_set(const double* point, size_t n, const double* values,
                                                         const size_t* offsets, size_t count, size_t* out) {
  if (!count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "project_finite_set: empty set");
  DATAMUNGE_TRY(dm_finite(point, n, "point"));
  for (size_t k = 0; k < count; ++k) {
    if (offsets[k + 1] - offsets[k] != n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "finite set: projection dimension mismatch");
    DATAMUNGE_TRY(dm_finite(values + offsets[k], n, "finite set"));
  }
  size_t best = 0;
  long double best_distance = (long double)INFINITY;
  for (size_t k = 0; k < count; ++k) {
    long double distance = 0;
    for (size_t i = 0; i < n; ++i) distance = hypotl(distance, (long double)point[i] - values[offsets[k] + i]);
    if (!isfinite(distance)) return datamunge_error(DATAMUNGE_OVERFLOW, "project_finite_set: nonfinite distance");
    if (distance < best_distance) {
      best_distance = distance;
      best = k;
    }
  }
  *out = best;
  return DATAMUNGE_OK;
}
