/** @file runge_kutta4.c
 *  @brief Checked classical RK4 trajectory producer (see runge_kutta4.h).
 */
#include <datamunge/algorithms/runge_kutta4.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

void datamunge_algorithms_RK4Run_free(datamunge_algorithms_RK4Run* r) {
  if (!r) return;
  datamunge_free(r->solution.t);
  datamunge_free(r->solution.y);
  datamunge_free(r->steps);
  datamunge_free(r->step_values);
  memset(r, 0, sizeof *r);
}

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "RK4: out of memory"); }

static datamunge_status finite_time(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "RK4: time range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

typedef struct rk4 {
  datamunge_algorithms_OdeSystem f;
  void* user;
  size_t d;
  datamunge_algorithms_RK4Run* out;
} rk4;

static datamunge_status evaluate(rk4* c, double time, const double* state, double* value) {
  ++c->out->rhs_calls;
  DATAMUNGE_TRY(c->f(time, state, c->d, value, c->user));
  for (size_t i = 0; i < c->d; ++i)
    if (!isfinite(value[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RK4: nonfinite derivative");
  return DATAMUNGE_OK;
}

static datamunge_status stage(const rk4* c, const double* state, double factor, const double* slope, double* result) {
  for (size_t i = 0; i < c->d; ++i) {
    result[i] = state[i];
    result[i] += factor * slope[i];
    if (!isfinite(result[i])) return datamunge_error(DATAMUNGE_OVERFLOW, "RK4: stage range");
  }
  return DATAMUNGE_OK;
}

static datamunge_status solve(datamunge_algorithms_OdeSystem f, void* user, const double* y0, size_t d, double t0,
                              double t1, int count, datamunge_algorithms_RK4Options o, bool capture,
                              datamunge_algorithms_RK4Run* out) {
  memset(out, 0, sizeof *out);
  if (!f || !d || count <= 0 || !isfinite(t0) || !isfinite(t1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RK4: callback/state/time/steps");
  for (size_t i = 0; i < d; ++i)
    if (!isfinite(y0[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RK4: nonfinite initial state");
  const size_t n = (size_t)count, max = SIZE_MAX;
  if (d == max || n == max || (o.max_steps && n > o.max_steps) || (o.max_dimension && d > o.max_dimension) ||
      (n + 1) > max / (d + 1) || (o.max_solution_entries && (n + 1) * (d + 1) > o.max_solution_entries) ||
      n > max / 4 || n > max / d || d > (max - 1) / 9)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RK4: intrinsic geometry policy");
  double h = (t1 - t0) / count;
  if (!isfinite(h)) DATAMUNGE_TRY(finite_time(((long double)t1 - t0) / count, &h));
  if (h == 0 && t0 != t1) return datamunge_error(DATAMUNGE_UNDERFLOW_ERROR, "RK4: vanished step");
  if ((n + 1) > SIZE_MAX / sizeof(double) || (n + 1) * d > SIZE_MAX / sizeof(double)) return no_memory();
  double* grid = datamunge_alloc((n + 1) * sizeof *grid);
  if (!grid) return no_memory();
  out->solution.t = grid;
  grid[0] = t0;
  double unused = 0;
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 1; i <= n; ++i) {
    grid[i] = i == n ? t1 : t0 + (double)i * h;
    if (!isfinite(grid[i]) && (st = finite_time((long double)t0 + (long double)i * h, &grid[i])) != DATAMUNGE_OK)
      goto fail;
    if (t0 != t1 && !((t1 > t0 && grid[i] > grid[i - 1]) || (t1 < t0 && grid[i] < grid[i - 1]))) {
      st = datamunge_error(DATAMUNGE_UNDERFLOW_ERROR, "RK4: nonadvancing grid");
      goto fail;
    }
    if ((st = finite_time((long double)grid[i - 1] + .5L * h, &unused)) != DATAMUNGE_OK) goto fail;
    if ((st = finite_time((long double)grid[i - 1] + h, &unused)) != DATAMUNGE_OK) goto fail;
  }
  out->step_size = h;
  out->solution.dim = d;
  out->solution.y = datamunge_alloc((n + 1) * d * sizeof(double));
  double* work = datamunge_alloc(8 * d * sizeof(double));
  if (!out->solution.y || !work) {
    datamunge_free(work);
    st = no_memory();
    goto fail;
  }
  memcpy(out->solution.y, y0, d * sizeof(double));
  out->solution.count = 1;
  {
    rk4 c = {f, user, d, out};
    double *k1 = work, *second = work + d, *k2 = work + 2 * d, *third = work + 3 * d, *k3 = work + 4 * d,
           *fourth = work + 5 * d, *k4 = work + 6 * d;
    size_t retained = 0, steps_capacity = 0;
    for (size_t i = 0; i < n; ++i) {
      const double* y = out->solution.y + i * d;
      double* after = out->solution.y + (i + 1) * d;
      if (capture) {
        const size_t cost = 9 * d + 1;
        if (cost > max - retained ||
            (o.max_trace_entries && (retained > o.max_trace_entries || cost > o.max_trace_entries - retained))) {
          st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "RK4: history policy");
          break;
        }
        retained += cost;
      }
      const double time = grid[i];
      double mid = 0, end = 0;
      if ((st = finite_time((long double)time + .5L * h, &mid)) != DATAMUNGE_OK) break;
      if ((st = finite_time((long double)time + h, &end)) != DATAMUNGE_OK) break;
      if ((st = evaluate(&c, time, y, k1)) != DATAMUNGE_OK) break;
      if ((st = stage(&c, y, .5 * h, k1, second)) != DATAMUNGE_OK) break;
      if ((st = evaluate(&c, mid, second, k2)) != DATAMUNGE_OK) break;
      if ((st = stage(&c, y, .5 * h, k2, third)) != DATAMUNGE_OK) break;
      if ((st = evaluate(&c, mid, third, k3)) != DATAMUNGE_OK) break;
      if ((st = stage(&c, y, h, k3, fourth)) != DATAMUNGE_OK) break;
      if ((st = evaluate(&c, end, fourth, k4)) != DATAMUNGE_OK) break;
      for (size_t j = 0; j < d; ++j) {
        after[j] = y[j];
        after[j] += (h / 6) * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]);
        if (!isfinite(after[j])) {
          st = datamunge_error(DATAMUNGE_OVERFLOW, "RK4: committed range");
          break;
        }
        ++out->scalar_updates;
      }
      if (st != DATAMUNGE_OK) break;
      if (capture) {
        if (out->step_count == steps_capacity) {
          const size_t cap = steps_capacity ? 2 * steps_capacity : 16;
          if (cap > SIZE_MAX / sizeof *out->steps || cap > SIZE_MAX / (9 * d * sizeof(double))) {
            st = no_memory();
            break;
          }
          datamunge_algorithms_RK4Step* s = datamunge_realloc(out->steps, cap * sizeof *s);
          if (s) out->steps = s;
          double* v = s ? datamunge_realloc(out->step_values, cap * 9 * d * sizeof *v) : NULL;
          if (!s || !v) {
            st = no_memory();
            break;
          }
          out->step_values = v;
          steps_capacity = cap;
        }
        datamunge_algorithms_RK4Step* s = &out->steps[out->step_count];
        s->index = i;
        s->time = time;
        s->midpoint_time = mid;
        s->endpoint_time = end;
        double* v = out->step_values + out->step_count * 9 * d;
        const double* parts[9] = {y, second, third, fourth, k1, k2, k3, k4, after};
        for (size_t p = 0; p < 9; ++p) memcpy(v + p * d, parts[p], d * sizeof(double));
        ++out->step_count;
      }
      ++out->solution.count;
    }
  }
  datamunge_free(work);
  if (st == DATAMUNGE_OK) return DATAMUNGE_OK;
fail:
  datamunge_algorithms_RK4Run_free(out);
  return st;
}

datamunge_status datamunge_algorithms_runge_kutta4_run(datamunge_algorithms_OdeSystem f, void* user, const double* y0,
                                                       size_t dim, double t0, double t1, int steps,
                                                       datamunge_algorithms_RK4Options options,
                                                       datamunge_algorithms_RK4Run* out) {
  return solve(f, user, y0, dim, t0, t1, steps, options, false, out);
}

datamunge_status datamunge_algorithms_runge_kutta4_trace(datamunge_algorithms_OdeSystem f, void* user, const double* y0,
                                                         size_t dim, double t0, double t1, int steps,
                                                         datamunge_algorithms_RK4Options options,
                                                         datamunge_algorithms_RK4Run* out) {
  return solve(f, user, y0, dim, t0, t1, steps, options, true, out);
}
