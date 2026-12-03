/** @file adaptive_differential_evolution.c
 *  @brief Adaptive differential evolution mutation and control histories
 *         (adaptive_differential_evolution.h). */
#include "boxed_search_detail.h"
#include "differential_evolution_detail.h"

#include <datamunge/base/alloc.h>
#include <datamunge/optim/adaptive_differential_evolution.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>
#include <float.h>
#include <math.h>
#include <string.h>

/** @brief std::lerp for double, per the P0811R3 reference algorithm. */
static double ade_lerp(double a, double b, double t) {
  double x;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/** @brief std::midpoint for double, per the P0811R3 reference algorithm. */
static double ade_midpoint(double a, double b) {
  const double lo = DBL_MIN * 2, hi = DBL_MAX / 2, abs_a = fabs(a), abs_b = fabs(b);
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief std::clamp(v, lo, hi) as min(max(v, lo), hi). */
static double ade_clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief Mutation scale and crossover probability. */
typedef struct ade_control {
  double scale;     /**< Differential multiplier. */
  double crossover; /**< Per-axis donor probability. */
} ade_control;

/** @brief Population rows (cap x n points), values and controls. */
typedef struct ade_pop {
  double*      points;
  double*      values;
  ade_control* controls;
  size_t       size;
} ade_pop;

/** @brief A strictly improving trial's control and improvement. */
typedef struct ade_success {
  ade_control control;
  long double improvement;
} ade_success;

/** @brief A successful SaDE crossover rate tagged with its generation and strategy. */
typedef struct ade_rate {
  size_t generation;
  size_t strategy;
  double rate;
} ade_rate;

/** @brief Run state shared by the helpers. */
typedef struct ade_state {
  const datamunge_optim_ArbitraryFunction* function;
  const double *                           lower, *upper;
  size_t                                   n, calls;
  double *                                 point, *best;
  double                                   best_value;
  datamunge_random_Source                  rng;
} ade_state;

static datamunge_status ade_observe(ade_state* s, const double* x, double* value) {
  DATAMUNGE_TRY(datamunge_optim_detail_score(s->function, x, s->n, value));
  ++s->calls;
  if (*value < s->best_value) {
    memcpy(s->best, x, s->n * sizeof(double));
    s->best_value = *value;
  }
  return DATAMUNGE_OK;
}

static datamunge_status ade_evaluate(ade_state* s, const double* unit, double* value) {
  size_t j;
  for (j = 0; j < s->n; ++j) s->point[j] = ade_lerp(s->lower[j], s->upper[j], unit[j]);
  return ade_observe(s, s->point, value);
}

static datamunge_status ade_uniform(ade_state* s, double* out) {
  double u = 0;
  DATAMUNGE_TRY(datamunge_random_uniform01(&s->rng, &u));
  *out = 0.0 + u * (1.0 - 0.0);
  return DATAMUNGE_OK;
}

static datamunge_status ade_index(ade_state* s, size_t top, size_t* out) {
  uint64_t v = 0;
  DATAMUNGE_TRY(datamunge_random_uniform_u64(&s->rng, 0, (uint64_t)top, &v));
  *out = (size_t)v;
  return DATAMUNGE_OK;
}

/** @brief A normal(mean, deviation) draw. */
static datamunge_status ade_normal(ade_state* s, double mean, double deviation, double* out) {
  double z = 0;
  DATAMUNGE_TRY(datamunge_random_normal(&s->rng, &z));
  *out = mean + deviation * z;
  return DATAMUNGE_OK;
}

/** @brief Stable top-down merge sort of indices by ascending value. */
static void ade_sort(const double* values, size_t* idx, size_t* tmp, size_t count) {
  size_t mid, i, j, k;
  if (count < 2) return;
  mid = count / 2;
  ade_sort(values, idx, tmp, mid);
  ade_sort(values, idx + mid, tmp, count - mid);
  i = 0, j = mid, k = 0;
  while (i < mid && j < count) tmp[k++] = values[idx[j]] < values[idx[i]] ? idx[j++] : idx[i++];
  while (i < mid) tmp[k++] = idx[i++];
  while (j < count) tmp[k++] = idx[j++];
  memcpy(idx, tmp, count * sizeof(size_t));
}

/** @brief Ascending sort of doubles (merge sort; only the sorted values are used). */
static void ade_sort_values(double* v, double* tmp, size_t count) {
  size_t mid, i, j, k;
  if (count < 2) return;
  mid = count / 2;
  ade_sort_values(v, tmp, mid);
  ade_sort_values(v + mid, tmp, count - mid);
  i = 0, j = mid, k = 0;
  while (i < mid && j < count) tmp[k++] = v[j] < v[i] ? v[j++] : v[i++];
  while (i < mid) tmp[k++] = v[i++];
  while (j < count) tmp[k++] = v[j++];
  memcpy(v, tmp, count * sizeof(double));
}

/** @brief Grows a buffer of @p elem-byte entries so that index @p need - 1 fits. */
static datamunge_status ade_reserve(void** data, size_t* cap, size_t need, size_t elem) {
  size_t next;
  void*  grown;
  if (need <= *cap) return DATAMUNGE_OK;
  next = *cap ? *cap : 8;
  while (next < need) {
    if (next > SIZE_MAX / 2 / elem) return datamunge_error(DATAMUNGE_NO_MEMORY, "adaptive DE: out of memory");
    next *= 2;
  }
  grown = datamunge_realloc(*data, next * elem);
  if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "adaptive DE: out of memory");
  *data = grown;
  *cap  = next;
  return DATAMUNGE_OK;
}

/** @brief SaDE window: per-generation attempts and the successful rates of those generations. */
typedef struct ade_window {
  size_t*   attempts; /**< 4 per generation entry. */
  size_t    begin, end, cap;
  size_t    first_generation;
  ade_rate* rates;
  size_t    rates_begin, rates_end, rates_cap;
  double*   scratch; /**< Rate gathering (2 x rate capacity). */
  size_t    scratch_cap;
} ade_window;

static datamunge_status ade_window_push_rate(ade_window* w, size_t generation, size_t strategy, double rate) {
  if (w->rates_end == w->rates_cap && w->rates_begin > 0) {
    memmove(w->rates, w->rates + w->rates_begin, (w->rates_end - w->rates_begin) * sizeof(ade_rate));
    w->rates_end -= w->rates_begin;
    w->rates_begin = 0;
  }
  DATAMUNGE_TRY(ade_reserve((void**)&w->rates, &w->rates_cap, w->rates_end + 1, sizeof(ade_rate)));
  w->rates[w->rates_end].generation = generation;
  w->rates[w->rates_end].strategy   = strategy;
  w->rates[w->rates_end++].rate     = rate;
  return DATAMUNGE_OK;
}

static datamunge_status ade_window_push(ade_window* w, const size_t attempts[4], size_t period) {
  if (w->end == w->cap && w->begin > 0) {
    memmove(w->attempts, w->attempts + 4 * w->begin, 4 * (w->end - w->begin) * sizeof(size_t));
    w->end -= w->begin;
    w->begin = 0;
  }
  DATAMUNGE_TRY(ade_reserve((void**)&w->attempts, &w->cap, w->end + 1, 4 * sizeof(size_t)));
  memcpy(w->attempts + 4 * w->end++, attempts, 4 * sizeof(size_t));
  if (w->end - w->begin > period) {
    ++w->begin;
    ++w->first_generation;
    while (w->rates_begin < w->rates_end && w->rates[w->rates_begin].generation < w->first_generation)
      ++w->rates_begin;
  }
  return DATAMUNGE_OK;
}

/** @brief SaDE strategy weights and crossover centers (medians) over the window. */
static datamunge_status ade_strategy_parameters(ade_window* w, double weights[4], double centers[4]) {
  const size_t count = w->rates_end - w->rates_begin;
  size_t       strategy, g, r;
  DATAMUNGE_TRY(ade_reserve((void**)&w->scratch, &w->scratch_cap, 2 * count + 2, sizeof(double)));
  for (strategy = 0; strategy < 4; ++strategy) {
    size_t attempts = 0, m = 0;
    for (g = w->begin; g < w->end; ++g) attempts += w->attempts[4 * g + strategy];
    for (r = w->rates_begin; r < w->rates_end; ++r)
      if (w->rates[r].strategy == strategy) w->scratch[m++] = w->rates[r].rate;
    weights[strategy] = w->end == w->begin ? 1 : 0.01 + (attempts == 0 ? 0 : (double)m / (double)attempts);
    if (m != 0) {
      ade_sort_values(w->scratch, w->scratch + m, m);
      centers[strategy] = w->scratch[m / 2];
      if (m % 2 == 0) centers[strategy] = ade_midpoint(centers[strategy], w->scratch[m / 2 - 1]);
    }
  }
  return DATAMUNGE_OK;
}

/** @brief A positive scale from repeated draws, capped at @p maximum (Cauchy or normal). */
static datamunge_status ade_draw_scale(ade_state* s, int cauchy, double location, double spread, double maximum,
                                       double* out) {
  double value = 0;
  while (value <= 0) {
    if (cauchy) {
      double u = 0;
      DATAMUNGE_TRY(datamunge_random_uniform01(&s->rng, &u));
      DATAMUNGE_TRY(datamunge_random_cauchy_quantile(u, location, spread, &value));
    } else {
      DATAMUNGE_TRY(ade_normal(s, location, spread, &value));
    }
  }
  *out = maximum < value ? maximum : value;
  return DATAMUNGE_OK;
}

/** @brief A normal(center, 0.1) crossover rate clipped to [0, 1]. */
static datamunge_status ade_draw_crossover(ade_state* s, double center, double* out) {
  double v = 0;
  DATAMUNGE_TRY(ade_normal(s, center, 0.1, &v));
  *out = ade_clamp(v, 0.0, 1.0);
  return DATAMUNGE_OK;
}

/** @brief Lehmer-mean scale and fitted crossover of the successes. */
static ade_control ade_fit_controls(const ade_success* successes, size_t count, datamunge_optim_AdaptiveDEMethod method) {
  long double largest = 1, weight_sum = 0, scale_sum = 0, scale_squared = 0, crossover_sum = 0, crossover_squared = 0;
  ade_control fit;
  size_t      i;
  for (i = 0; i < count; ++i) largest = largest < successes[i].improvement ? successes[i].improvement : largest;
  for (i = 0; i < count; ++i) {
    const long double weight = method == DATAMUNGE_OPTIM_ADE_JADE ? 1 : successes[i].improvement / largest;
    const double      f = successes[i].control.scale, cr = successes[i].control.crossover;
    weight_sum += weight;
    scale_sum += weight * f;
    scale_squared += weight * f * f;
    crossover_sum += weight * cr;
    crossover_squared += weight * cr * cr;
  }
  fit.crossover = method == DATAMUNGE_OPTIM_ADE_LSHADE
                      ? (crossover_sum > 0 ? (double)(crossover_squared / crossover_sum) : -1)
                      : (double)(crossover_sum / weight_sum);
  fit.scale = (double)(scale_squared / scale_sum);
  return fit;
}

datamunge_optim_AdaptiveDEOptions datamunge_optim_AdaptiveDEOptions_default(void) {
  datamunge_optim_AdaptiveDEOptions o;
  o.evaluations        = 1000;
  o.seed               = 42;
  o.method             = DATAMUNGE_OPTIM_ADE_JDE;
  o.population         = 24;
  o.pbest_fraction     = 0.2;
  o.jade_learning      = 0.1;
  o.learning_period    = 20;
  o.history_size       = 6;
  o.minimum_population = 4;
  o.archive            = 1;
  return o;
}

datamunge_status datamunge_optim_AdaptiveDifferentialEvolution_optimize(
    const datamunge_optim_AdaptiveDEOptions* o, const datamunge_optim_ArbitraryFunction* function,
    double* coordinates, size_t n, const double* lower, size_t lower_size, const double* upper, size_t upper_size,
    double* value) {
  const datamunge_optim_AdaptiveDEMethod method = o->method;
  const int jade = method == DATAMUNGE_OPTIM_ADE_JADE, shade = method == DATAMUNGE_OPTIM_ADE_SHADE;
  const int linear = method == DATAMUNGE_OPTIM_ADE_LSHADE, history = shade || linear;
  const int sade = method == DATAMUNGE_OPTIM_ADE_SADE, jde = method == DATAMUNGE_OPTIM_ADE_JDE;
  const int pbest = jade || history;
  ade_state                          s;
  datamunge_random_MersenneTwister64 engine;
  ade_pop                            pop, next;
  ade_window                         window;
  ade_control*                       memories = NULL;
  ade_success*                       successes = NULL;
  double *                           block = NULL, *archive = NULL, *displaced = NULL, *trial, *gather = NULL;
  double*                            gather_values = NULL;
  ade_control*                       gather_controls = NULL;
  size_t *                           order = NULL, *tmp = NULL;
  size_t                             cap, memory_count, next_memory = 0, archive_size = 0, generation = 0, i, j;
  double                             centers[4] = {0.5, 0.5, 0.5, 0.5};
  datamunge_status                   st = DATAMUNGE_OK;

  DATAMUNGE_TRY(datamunge_optim_detail_validate_box(n, lower, lower_size, upper, upper_size, o->evaluations));
  if (o->population < 6 || !(pbest || sade || jde) || (history && o->history_size == 0) ||
      (sade && o->learning_period == 0) || ((jade || linear) && !(o->pbest_fraction > 0 && o->pbest_fraction <= 1)) ||
      (jade && !(o->jade_learning > 0 && o->jade_learning <= 1)) ||
      (linear && (o->minimum_population < 4 || o->minimum_population > o->population)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid adaptive differential evolution controls");

  memset(&window, 0, sizeof window);
  cap          = o->population < o->evaluations ? o->population : o->evaluations;
  memory_count = history ? o->history_size : 1;
  if (n > SIZE_MAX / sizeof(double) / 8 / cap || memory_count > SIZE_MAX / sizeof(ade_control))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "adaptive DE: out of memory");
  block         = (double*)datamunge_calloc(2 * cap * n + 2 * cap + 3 * n, sizeof(double));
  archive       = (double*)datamunge_calloc(2 * cap * n, sizeof(double));
  displaced     = (double*)datamunge_calloc(cap * n, sizeof(double));
  gather        = (double*)datamunge_calloc(cap * n, sizeof(double));
  gather_values = (double*)datamunge_calloc(cap, sizeof(double));
  gather_controls = (ade_control*)datamunge_calloc(cap, sizeof(ade_control));
  pop.controls  = (ade_control*)datamunge_calloc(cap, sizeof(ade_control));
  next.controls = (ade_control*)datamunge_calloc(cap, sizeof(ade_control));
  memories      = (ade_control*)datamunge_calloc(memory_count, sizeof(ade_control));
  successes     = (ade_success*)datamunge_calloc(cap, sizeof(ade_success));
  order         = (size_t*)datamunge_calloc(cap, sizeof(size_t));
  tmp           = (size_t*)datamunge_calloc(cap, sizeof(size_t));
  if (!block || !archive || !displaced || !gather || !gather_values || !gather_controls || !pop.controls || !next.controls || !memories || !successes ||
      !order || !tmp) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "adaptive DE: out of memory");
    goto done;
  }
  pop.points  = block;
  next.points = block + cap * n;
  pop.values  = block + 2 * cap * n;
  next.values = pop.values + cap;
  s.point     = next.values + cap;
  s.best      = s.point + n;
  trial       = s.best + n;
  for (i = 0; i < memory_count; ++i) memories[i].scale = memories[i].crossover = 0.5;

  memcpy(s.point, coordinates, n * sizeof(double));
  st = datamunge_optim_detail_normalize_start(s.point, n, lower, upper, pop.points);
  if (st != DATAMUNGE_OK) goto done;
  s.function   = function;
  s.lower      = lower;
  s.upper      = upper;
  s.n          = n;
  s.calls      = 0;
  s.best_value = INFINITY;
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  s.rng = datamunge_random_MersenneTwister64_source(&engine);
  st    = ade_observe(&s, s.point, &pop.values[0]);
  if (st != DATAMUNGE_OK) goto done;
  pop.controls[0].scale     = 0.5;
  pop.controls[0].crossover = jde ? 0.9 : 0.5;
  pop.size                  = 1;
  while (s.calls < o->evaluations && pop.size < o->population) {
    double* individual = pop.points + pop.size * n;
    for (j = 0; j < n; ++j) {
      st = ade_uniform(&s, &individual[j]);
      if (st != DATAMUNGE_OK) goto done;
    }
    st = ade_evaluate(&s, individual, &pop.values[pop.size]);
    if (st != DATAMUNGE_OK) goto done;
    pop.controls[pop.size].scale     = 0.5;
    pop.controls[pop.size].crossover = jde ? 0.9 : 0.5;
    ++pop.size;
  }

  while (s.calls < o->evaluations) {
    const size_t size     = pop.size;
    const size_t left     = o->evaluations - s.calls;
    const size_t to_score = left < size ? left : size;
    size_t       displaced_count = 0, success_count = 0, attempts[4] = {0, 0, 0, 0}, target;
    double       weights[4] = {1, 1, 1, 1}, total = 0;
    for (i = 0; i < size; ++i) order[i] = i;
    ade_sort(pop.values, order, tmp, size);
    memcpy(next.points, pop.points, size * n * sizeof(double));
    memcpy(next.values, pop.values, size * sizeof(double));
    memcpy(next.controls, pop.controls, size * sizeof(ade_control));
    next.size = size;
    if (sade) {
      st = ade_strategy_parameters(&window, weights, centers);
      if (st != DATAMUNGE_OK) goto done;
    }
    for (i = 0; i < 4; ++i) total += weights[i];

    for (target = 0; target < to_score; ++target) {
      const double*     parent = pop.points + target * n;
      const double      parent_value = pop.values[target];
      ade_control       control = pop.controls[target];
      size_t            strategy = 0, elite = order[0], donors[5] = {0, 0, 0, 0, 0}, axis = 0;
      const double*     second = NULL;
      double            interpolation = 0, trial_value = 0;
      if (jde) {
        double u = 0;
        st       = ade_uniform(&s, &u);
        if (st != DATAMUNGE_OK) goto done;
        if (u < 0.1) {
          st = ade_uniform(&s, &u);
          if (st != DATAMUNGE_OK) goto done;
          control.scale = 0.1 + 0.9 * u;
        }
        st = ade_uniform(&s, &u);
        if (st != DATAMUNGE_OK) goto done;
        if (u < 0.1) {
          st = ade_uniform(&s, &control.crossover);
          if (st != DATAMUNGE_OK) goto done;
        }
      } else if (sade) {
        double u = 0, acc = 0;
        st       = datamunge_random_uniform01(&s.rng, &u);
        if (st != DATAMUNGE_OK) goto done;
        u        = u * total;
        strategy = 3;
        for (i = 0; i < 4; ++i) {
          acc += weights[i];
          if (u < acc) {
            strategy = i;
            break;
          }
        }
        ++attempts[strategy];
        st = ade_draw_scale(&s, 0, 0.5, 0.3, 2, &control.scale);
        if (st != DATAMUNGE_OK) goto done;
        st = ade_draw_crossover(&s, centers[strategy], &control.crossover);
        if (st != DATAMUNGE_OK) goto done;
      } else {
        size_t index = 0;
        ade_control center;
        st = ade_index(&s, memory_count - 1, &index);
        if (st != DATAMUNGE_OK) goto done;
        center = memories[index];
        st     = ade_draw_scale(&s, 1, center.scale, 0.1, 1, &control.scale);
        if (st != DATAMUNGE_OK) goto done;
        if (center.crossover < 0) {
          control.crossover = 0;
        } else {
          st = ade_draw_crossover(&s, center.crossover, &control.crossover);
          if (st != DATAMUNGE_OK) goto done;
        }
      }

      if (pbest) {
        double fraction = o->pbest_fraction, ceiling;
        size_t top, pick = 0, index = 0;
        if (shade) {
          double u = 0;
          st       = ade_uniform(&s, &u);
          if (st != DATAMUNGE_OK) goto done;
          fraction = ade_lerp(2.0 / (double)size, 0.2, u);
        }
        ceiling = ceil(fraction * (double)size);
        top     = (size_t)ceiling;
        top     = top < 2 ? 2 : top;
        top     = size < top ? size : top;
        st      = ade_index(&s, top - 1, &pick);
        if (st != DATAMUNGE_OK) goto done;
        elite = order[pick];
        st    = datamunge_optim_random_distinct_indices(&s.rng, size, target, 1, donors);
        if (st != DATAMUNGE_OK) goto done;
        do {
          st = ade_index(&s, size + archive_size - 1, &index);
          if (st != DATAMUNGE_OK) goto done;
        } while (index == target || index == donors[0]);
        second = index < size ? pop.points + index * n : archive + (index - size) * n;
      } else {
        st = datamunge_optim_random_distinct_indices(&s.rng, size, target, strategy == 1 || strategy == 2 ? 5 : 3,
                                                     donors);
        if (st != DATAMUNGE_OK) goto done;
      }
      st = ade_index(&s, n - 1, &axis);
      if (st != DATAMUNGE_OK) goto done;
      if (strategy == 3) {
        st = ade_uniform(&s, &interpolation);
        if (st != DATAMUNGE_OK) goto done;
      }
      memcpy(trial, parent, n * sizeof(double));
      for (j = 0; j < n; ++j) {
        double f, a, x, mutant;
        if (lower[j] == upper[j]) continue;
        if (strategy != 3 && j != axis) {
          double u = 0;
          st       = ade_uniform(&s, &u);
          if (st != DATAMUNGE_OK) goto done;
          if (u >= control.crossover) continue;
        }
        f = control.scale;
        a = pop.points[donors[0] * n + j];
        x = parent[j];
        if (pbest) {
          mutant = x + f * (pop.points[elite * n + j] - x) + f * (a - second[j]);
          if (mutant < 0) mutant = 0.5 * x;
          if (mutant > 1) mutant = ade_midpoint(x, 1.0);
        } else {
          const double b = pop.points[donors[1] * n + j], c = pop.points[donors[2] * n + j];
          if (strategy == 3) {
            mutant = x + interpolation * (a - x) + f * (b - c);
          } else {
            mutant = a + f * (b - c);
            if (strategy == 1 || strategy == 2)
              mutant += f * (pop.points[donors[3] * n + j] - pop.points[donors[4] * n + j]);
            if (strategy == 1) mutant += f * (pop.points[elite * n + j] - a);
          }
        }
        trial[j] = ade_clamp(mutant, 0.0, 1.0);
      }

      st = ade_evaluate(&s, trial, &trial_value);
      if (st != DATAMUNGE_OK) goto done;
      if (trial_value < parent_value) {
        if (pbest) {
          successes[success_count].control       = control;
          successes[success_count++].improvement = (long double)parent_value - trial_value;
          if (o->archive) memcpy(displaced + displaced_count++ * n, parent, n * sizeof(double));
        }
        if (sade) {
          st = ade_window_push_rate(&window, generation, strategy, control.crossover);
          if (st != DATAMUNGE_OK) goto done;
        }
      }
      if (trial_value <= parent_value) {
        memcpy(next.points + target * n, trial, n * sizeof(double));
        next.values[target]   = trial_value;
        next.controls[target] = control;
      }
    }

    if (sade) {
      st = ade_window_push(&window, attempts, o->learning_period);
      if (st != DATAMUNGE_OK) goto done;
    }
    ++generation;
    if (success_count != 0) {
      const ade_control fit = ade_fit_controls(successes, success_count, method);
      if (jade) {
        memories[0].scale     = ade_lerp(memories[0].scale, fit.scale, o->jade_learning);
        memories[0].crossover = ade_lerp(memories[0].crossover, fit.crossover, o->jade_learning);
      } else {
        memories[next_memory] = fit;
        next_memory           = (next_memory + 1) % memory_count;
      }
    }
    if (linear) {
      const double fraction = (double)s.calls / (double)o->evaluations;
      const size_t desired  = (size_t)round(
          ade_lerp((double)o->population, (double)o->minimum_population, fraction));
      if (desired < next.size) {
        for (i = 0; i < next.size; ++i) order[i] = i;
        ade_sort(next.values, order, tmp, next.size);
        for (i = 0; i < desired; ++i) {
          memcpy(gather + i * n, next.points + order[i] * n, n * sizeof(double));
          gather_values[i]   = next.values[order[i]];
          gather_controls[i] = next.controls[order[i]];
        }
        memcpy(next.points, gather, desired * n * sizeof(double));
        memcpy(next.values, gather_values, desired * sizeof(double));
        memcpy(next.controls, gather_controls, desired * sizeof(ade_control));
        next.size = desired;
      }
    }
    {
      ade_pop swap = pop;
      pop          = next;
      next         = swap;
    }
    for (i = 0; i < displaced_count; ++i)
      memcpy(archive + archive_size++ * n, displaced + i * n, n * sizeof(double));
    while (archive_size > pop.size) {
      size_t drop = 0;
      st          = ade_index(&s, archive_size - 1, &drop);
      if (st != DATAMUNGE_OK) goto done;
      if (drop != archive_size - 1) {
        memcpy(trial, archive + drop * n, n * sizeof(double));
        memcpy(archive + drop * n, archive + (archive_size - 1) * n, n * sizeof(double));
        memcpy(archive + (archive_size - 1) * n, trial, n * sizeof(double));
      }
      --archive_size;
    }
  }
  memcpy(coordinates, s.best, n * sizeof(double));
  *value = s.best_value;
done:
  datamunge_free(block);
  datamunge_free(archive);
  datamunge_free(displaced);
  datamunge_free(gather);
  datamunge_free(gather_values);
  datamunge_free(gather_controls);
  datamunge_free(pop.controls);
  datamunge_free(next.controls);
  datamunge_free(memories);
  datamunge_free(successes);
  datamunge_free(order);
  datamunge_free(tmp);
  datamunge_free(window.attempts);
  datamunge_free(window.rates);
  datamunge_free(window.scratch);
  return st;
}
