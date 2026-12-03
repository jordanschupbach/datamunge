/** @file random_restart_hill_climbing.c
 *  @brief Random-restart coordinate search and objective grid (see
 *         random_restart_hill_climbing.h). */
#include <datamunge/algorithms/random_restart_hill_climbing.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

static datamunge_status hc_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "hill climb: out of memory"); }

/** @brief Historical xorshift step mapped to the 53-bit grid on [0, 1). */
static double hc_uniform(uint64_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 7;
  *state ^= *state << 17;
  return (double)(*state >> 11) * (1. / 9007199254740992.);
}

static datamunge_status hc_grow(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t grow = *cap ? *cap : 16;
  while (grow < need) {
    if (grow > SIZE_MAX / 2) return hc_oom();
    grow *= 2;
  }
  if (grow > SIZE_MAX / elem) return hc_oom();
  void* q = datamunge_realloc(*p, grow * elem);
  if (!q) return hc_oom();
  *p = q;
  *cap = grow;
  return DATAMUNGE_OK;
}

typedef struct hc_state {
  datamunge_algorithms_HillObjective f;
  void* ctx;
  size_t d;
  const datamunge_algorithms_HillClimbOptions* o;
  bool capture;
  datamunge_algorithms_HillClimbRun* out;
  size_t history, step_cap, pool_size, pool_cap;
} hc_state;

static datamunge_status hc_admit(hc_state* s) {
  if (!s->capture) return DATAMUNGE_OK;
  const size_t cost = 3 * s->d + 1;
  if (cost > SIZE_MAX - s->history ||
      (s->o->max_trace_entries && (s->history > s->o->max_trace_entries || cost > s->o->max_trace_entries - s->history)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "hill climb: history policy");
  s->history += cost;
  return DATAMUNGE_OK;
}

static datamunge_status hc_evaluate(hc_state* s, const double* x, double* v) {
  datamunge_algorithms_HillClimbRun* out = s->out;
  if (out->evaluations == SIZE_MAX || (s->o->max_evaluations && out->evaluations >= s->o->max_evaluations))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "hill climb: evaluation policy");
  ++out->evaluations;
  DATAMUNGE_TRY(s->f(s->ctx, x, s->d, v));
  if (!isfinite(*v)) return datamunge_error(DATAMUNGE_OVERFLOW, "hill climb: nonfinite objective");
  return DATAMUNGE_OK;
}

/** @brief Appends one record with its before/candidate/after points. */
static datamunge_status hc_record(hc_state* s, const datamunge_algorithms_HillClimbStep* step, const double* before,
                                  const double* candidate, const double* after) {
  datamunge_algorithms_HillClimbRun* out = s->out;
  const size_t d = s->d;
  DATAMUNGE_TRY(hc_grow((void**)&out->steps, &s->step_cap, out->step_count + 1, sizeof *out->steps));
  DATAMUNGE_TRY(hc_grow((void**)&out->step_points, &s->pool_cap, s->pool_size + 3 * d, sizeof(double)));
  datamunge_algorithms_HillClimbStep rec = *step;
  rec.values_offset = s->pool_size;
  memcpy(out->step_points + s->pool_size, before, d * sizeof(double));
  memcpy(out->step_points + s->pool_size + d, candidate, d * sizeof(double));
  memcpy(out->step_points + s->pool_size + 2 * d, after, d * sizeof(double));
  s->pool_size += 3 * d;
  out->steps[out->step_count++] = rec;
  return DATAMUNGE_OK;
}

static datamunge_status hc_search(hc_state* s, const double* lo, const double* hi, double initial_step, double* x,
                                  double* candidate, double* before) {
  const size_t d = s->d;
  const datamunge_algorithms_HillClimbOptions* o = s->o;
  datamunge_algorithms_HillClimbRun* out = s->out;
  uint64_t rng = o->seed ? o->seed : 0x9E3779B97F4A7C15ULL;
  for (size_t restart = 0; restart < o->restarts; ++restart) {
    for (size_t i = 0; i < d; ++i) {
      const double u = hc_uniform(&rng), width = hi[i] - lo[i];
      /* Infinite width means opposite-sign endpoints, where std::lerp is u * hi + (1 - u) * lo. */
      double v = isfinite(width) ? lo[i] + width * u : u * hi[i] + (1 - u) * lo[i];
      v = v < lo[i] ? lo[i] : (hi[i] < v ? hi[i] : v); /* std::clamp */
      x[i] = v;
    }
    DATAMUNGE_TRY(hc_admit(s));
    double value, step = initial_step;
    DATAMUNGE_TRY(hc_evaluate(s, x, &value));
    if (s->capture) {
      const datamunge_algorithms_HillClimbStep rec = {restart, d, step, true, true, true, 0, value, value, value};
      DATAMUNGE_TRY(hc_record(s, &rec, x, x, x));
    }
    while (step > o->minimum_step) {
      bool improved = false;
      for (size_t i = 0; i < d; ++i)
        for (int sign = 0; sign < 2; ++sign) {
          const double change = sign ? -step : step;
          if (out->proposals == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "hill climb: proposal capacity");
          ++out->proposals;
          DATAMUNGE_TRY(hc_admit(s));
          memcpy(candidate, x, d * sizeof(double));
          candidate[i] += change;
          const bool evaluated = candidate[i] >= lo[i] && candidate[i] <= hi[i];
          if (s->capture) memcpy(before, x, d * sizeof(double));
          const double old = value;
          double proposed = 0;
          bool accepted = false;
          if (evaluated) {
            DATAMUNGE_TRY(hc_evaluate(s, candidate, &proposed));
            if (proposed > value) {
              memcpy(x, candidate, d * sizeof(double));
              value = proposed;
              accepted = true;
              improved = true;
              ++out->accepted;
            }
          }
          if (s->capture) {
            const datamunge_algorithms_HillClimbStep rec = {restart, i, step, false, evaluated, accepted,
                                                            0,       old, proposed, value};
            DATAMUNGE_TRY(hc_record(s, &rec, before, candidate, x));
          }
        }
      if (!improved) {
        step *= .5;
        ++out->shrinks;
      }
    }
    if (!out->found || value > out->best_value) {
      memcpy(out->best_x, x, d * sizeof(double));
      out->best_value = value;
      out->found = true;
    }
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_HillClimbRun_free(datamunge_algorithms_HillClimbRun* run) {
  if (!run) return;
  datamunge_free(run->best_x);
  datamunge_free(run->steps);
  datamunge_free(run->step_points);
  memset(run, 0, sizeof *run);
}

datamunge_status datamunge_algorithms_hill_climb(datamunge_algorithms_HillObjective objective, void* ctx,
                                                 const double* lo, const double* hi, size_t d,
                                                 const datamunge_algorithms_HillClimbOptions* o, bool capture,
                                                 datamunge_algorithms_HillClimbRun* out) {
  memset(out, 0, sizeof *out);
  if (!objective || !d || !isfinite(o->step_fraction) || o->step_fraction <= 0 || !isfinite(o->minimum_step) ||
      o->minimum_step <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hill climb: invalid domain/callback/step");
  if ((o->max_dimensions && d > o->max_dimensions) || (o->max_restarts && o->restarts > o->max_restarts) ||
      d > (SIZE_MAX - 1) / 3)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "hill climb: input capacity");
  double initial_step = 0;
  for (size_t i = 0; i < d; ++i) {
    if (!isfinite(lo[i]) || !isfinite(hi[i]) || hi[i] < lo[i])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hill climb: bounds");
    const double width = hi[i] - lo[i];
    const double step =
        isfinite(width) ? o->step_fraction * width : (double)(o->step_fraction * ((long double)hi[i] - lo[i]));
    if (!isfinite(step)) return datamunge_error(DATAMUNGE_OVERFLOW, "hill climb: initial step");
    if (initial_step < step) initial_step = step; /* std::max */
  }
  if (d > SIZE_MAX / sizeof(double) / 3) return hc_oom();
  double* work = (double*)datamunge_alloc(3 * d * sizeof(double));
  out->best_x = (double*)datamunge_alloc(d * sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!work || !out->best_x) st = hc_oom();
  out->dimension = d;
  if (st == DATAMUNGE_OK) {
    hc_state s = {objective, ctx, d, o, capture, out, 0, 0, 0, 0};
    st = hc_search(&s, lo, hi, initial_step, work, work + d, work + 2 * d);
  }
  datamunge_free(work);
  if (st == DATAMUNGE_OK && !out->found) {
    datamunge_free(out->best_x);
    out->best_x = NULL;
  }
  if (st != DATAMUNGE_OK) datamunge_algorithms_HillClimbRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_hill_wave_objective(const double* x, size_t n, double* out) {
  if (n != 1 || !isfinite(x[0]))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hill wave: one finite coordinate required");
  const double scaled = 2.2 * x[0], value = sin(x[0]) + sin(scaled) + .3 * x[0];
  if (!isfinite(scaled) || !isfinite(value)) return datamunge_error(DATAMUNGE_OVERFLOW, "hill wave: nonfinite value");
  *out = value;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_HillGrid_free(datamunge_algorithms_HillGrid* grid) {
  if (!grid) return;
  datamunge_free(grid->x);
  datamunge_free(grid->values);
  memset(grid, 0, sizeof *grid);
}

static datamunge_status hc_grid(datamunge_algorithms_HillObjective f, void* ctx, double lo, double hi, double step,
                                size_t max_points, datamunge_algorithms_HillGrid* g) {
  size_t xcap = 0, vcap = 0;
  for (double x = lo; x <= hi;) {
    if (max_points && g->count >= max_points)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "hill grid: allocation policy");
    double value;
    DATAMUNGE_TRY(f(ctx, &x, 1, &value));
    if (!isfinite(value)) return datamunge_error(DATAMUNGE_OVERFLOW, "hill grid: nonfinite objective");
    DATAMUNGE_TRY(hc_grow((void**)&g->x, &xcap, g->count + 1, sizeof(double)));
    DATAMUNGE_TRY(hc_grow((void**)&g->values, &vcap, g->count + 1, sizeof(double)));
    g->x[g->count] = x;
    g->values[g->count] = value;
    ++g->count;
    if (g->count == 1 || value > g->maximum_value) {
      g->maximum_x = x;
      g->maximum_value = value;
    }
    const double next = x + step;
    if (next > hi) break;
    if (!isfinite(next) || next <= x) return datamunge_error(DATAMUNGE_OVERFLOW, "hill grid: nonadvancing step");
    x = next;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hill_objective_grid(datamunge_algorithms_HillObjective objective, void* ctx,
                                                          double lo, double hi, double step, size_t max_points,
                                                          datamunge_algorithms_HillGrid* out) {
  memset(out, 0, sizeof *out);
  if (!objective || !isfinite(lo) || !isfinite(hi) || hi < lo || !isfinite(step) || step <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hill grid: invalid inputs");
  const datamunge_status st = hc_grid(objective, ctx, lo, hi, step, max_points, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_HillGrid_free(out);
  return st;
}
