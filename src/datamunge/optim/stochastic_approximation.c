/** @file stochastic_approximation.c
 *  @brief Paired-probe gradient estimation and normalized boxed descent
 *         (stochastic_approximation.h). */
#include "boxed_search_detail.h"

#include <datamunge/base/alloc.h>
#include <datamunge/optim/stochastic_approximation.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

/** @brief std::lerp for double, per the P0811R3 reference algorithm. */
static double sa_lerp(double a, double b, double t) {
  double x;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/** @brief std::clamp(v, lo, hi) as min(max(v, lo), hi). */
static double sa_clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief std::clamp for long double. */
static long double sa_clampl(long double v, long double lo, long double hi) {
  const long double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief Counts checked objective calls and keeps the earliest best point. */
typedef struct sa_counter {
  const datamunge_optim_ArbitraryFunction* function; /**< Objective. */
  size_t                                   n;        /**< Dimension. */
  size_t                                   calls;    /**< Completed calls. */
  double*                                  best;     /**< Earliest best point (n). */
  double                                   best_value; /**< Best value (+inf before the first call). */
} sa_counter;

static datamunge_status sa_evaluate(sa_counter* c, const double* x, double* value) {
  DATAMUNGE_TRY(datamunge_optim_detail_score(c->function, x, c->n, value));
  ++c->calls;
  if (*value < c->best_value) {
    memcpy(c->best, x, c->n * sizeof(double));
    c->best_value = *value;
  }
  return DATAMUNGE_OK;
}

datamunge_optim_StochasticApproximationOptions datamunge_optim_StochasticApproximationOptions_default(void) {
  datamunge_optim_StochasticApproximationOptions o;
  o.evaluations        = 1000;
  o.seed               = 42;
  o.method             = DATAMUNGE_OPTIM_SA_SPSA;
  o.gain               = 0.1;
  o.perturbation       = 0.1;
  o.stability          = 10;
  o.gain_decay         = 0.602;
  o.perturbation_decay = 0.101;
  return o;
}

datamunge_status datamunge_optim_StochasticApproximation_optimize(
    const datamunge_optim_StochasticApproximationOptions* o, const datamunge_optim_ArbitraryFunction* function,
    double* coordinates, size_t n, const double* lower, size_t lower_size, const double* upper, size_t upper_size,
    double* value) {
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            rng;
  sa_counter                         c;
  double *                           block, *start, *unit, *point, *direction, *plus, *minus;
  double                             first = 0;
  size_t                             j, step, free_axes = 0;
  int                                spsa;
  datamunge_status                   st = DATAMUNGE_OK;

  DATAMUNGE_TRY(datamunge_optim_detail_validate_box(n, lower, lower_size, upper, upper_size, o->evaluations));
  if ((o->method != DATAMUNGE_OPTIM_SA_SPSA && o->method != DATAMUNGE_OPTIM_SA_RDSA) ||
      !(isfinite(o->gain) && o->gain > 0 && o->perturbation > 0 && o->perturbation <= 1 && isfinite(o->stability) &&
        o->stability >= 0 && isfinite(o->gain_decay) && o->gain_decay >= 0 && isfinite(o->perturbation_decay) &&
        o->perturbation_decay >= 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid stochastic approximation controls");
  if (n > SIZE_MAX / sizeof(double) / 8) return datamunge_error(DATAMUNGE_NO_MEMORY, "stochastic approximation: out of memory");
  block = (double*)datamunge_calloc(8 * n, sizeof(double));
  if (!block) return datamunge_error(DATAMUNGE_NO_MEMORY, "stochastic approximation: out of memory");
  start     = block;
  unit      = block + n;
  point     = block + 2 * n;
  direction = block + 3 * n;
  plus      = block + 4 * n;
  minus     = block + 5 * n;
  c.best    = block + 6 * n;
  memcpy(start, coordinates, n * sizeof(double));
  st = datamunge_optim_detail_normalize_start(start, n, lower, upper, unit);
  if (st != DATAMUNGE_OK) goto done;
  c.function   = function;
  c.n          = n;
  c.calls      = 0;
  c.best_value = INFINITY;
  st           = sa_evaluate(&c, start, &first);
  if (st != DATAMUNGE_OK) goto done;

  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  rng  = datamunge_random_MersenneTwister64_source(&engine);
  spsa = o->method == DATAMUNGE_OPTIM_SA_SPSA;
  for (j = 0; j < n; ++j) free_axes += lower[j] != upper[j];
  for (step = 1; o->evaluations - c.calls >= 2; ++step) {
    double      norm = 0, radius, spread, gain, positive_d = 0, negative_d = 0;
    long double positive, negative, squared_span = 0, scale;
    for (j = 0; j < n; ++j) {
      direction[j] = 0;
      if (lower[j] != upper[j]) {
        if (spsa) {
          int sign = 0;
          st       = datamunge_random_bernoulli(&rng, 0.5, &sign);
          direction[j] = sign ? 1 : -1;
        } else {
          st = datamunge_random_normal(&rng, &direction[j]);
        }
        if (st != DATAMUNGE_OK) goto done;
        norm += direction[j] * direction[j];
      }
    }
    radius = o->perturbation / pow((double)step, o->perturbation_decay);
    spread = spsa || norm == 0 ? radius : radius / sqrt(norm);
    for (j = 0; j < n; ++j) {
      plus[j]  = sa_clamp(unit[j] + spread * direction[j], 0.0, 1.0);
      minus[j] = sa_clamp(unit[j] - spread * direction[j], 0.0, 1.0);
      point[j] = sa_lerp(lower[j], upper[j], plus[j]);
    }
    st = sa_evaluate(&c, point, &positive_d);
    if (st != DATAMUNGE_OK) goto done;
    for (j = 0; j < n; ++j) point[j] = sa_lerp(lower[j], upper[j], minus[j]);
    st = sa_evaluate(&c, point, &negative_d);
    if (st != DATAMUNGE_OK) goto done;
    positive = positive_d;
    negative = negative_d;
    gain     = o->gain / pow(o->stability + (double)step, o->gain_decay);
    if (gain == 0 || positive == negative) continue;
    for (j = 0; j < n; ++j) {
      direction[j] = plus[j] - minus[j];
      squared_span += (long double)direction[j] * direction[j];
    }
    if (squared_span == 0) continue;
    scale = (long double)gain * (positive - negative);
    for (j = 0; j < n; ++j) {
      long double displacement;
      if (direction[j] == 0) continue;
      displacement = spsa ? scale / direction[j]
                          : scale * ((long double)free_axes * (long double)direction[j] / squared_span);
      unit[j] = (double)sa_clampl(unit[j] - displacement, 0.0L, 1.0L);
    }
  }
  if (c.calls < o->evaluations) {
    double last = 0;
    for (j = 0; j < n; ++j) point[j] = sa_lerp(lower[j], upper[j], unit[j]);
    st = sa_evaluate(&c, point, &last);
    if (st != DATAMUNGE_OK) goto done;
  }
  memcpy(coordinates, c.best, n * sizeof(double));
  *value = c.best_value;
done:
  datamunge_free(block);
  return st;
}
