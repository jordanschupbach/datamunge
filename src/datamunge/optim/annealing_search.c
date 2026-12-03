/** @file annealing_search.c
 *  @brief Normalized annealing proposals, q-acceptance and coordinate reannealing
 *         (annealing_search.h). */
#include "boxed_search_detail.h"

#include <datamunge/base/alloc.h>
#include <datamunge/optim/annealing_search.h>
#include <datamunge/random/random.h>
#include <datamunge/random/variates.h>
#include <float.h>
#include <math.h>
#include <string.h>

/** @brief std::lerp for double, per the P0811R3 reference algorithm. */
static double an_lerp(double a, double b, double t) {
  double x;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/** @brief std::clamp(v, lo, hi) as min(max(v, lo), hi). */
static double an_clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief Annealing run state: the counted objective, the box and the record in unit coordinates. */
typedef struct an_state {
  const datamunge_optim_ArbitraryFunction* function;   /**< Objective. */
  size_t                                   n;          /**< Dimension. */
  const double*                            lower;      /**< Lower bounds. */
  const double*                            upper;      /**< Upper bounds. */
  size_t                                   calls;      /**< Completed calls. */
  double*                                  best;       /**< Earliest best point (n). */
  double                                   best_value; /**< Best value (+inf before the first call). */
  double*                                  best_unit;  /**< Unit coordinates of the record (n). */
  double*                                  point;      /**< Mapping scratch (n). */
} an_state;

static datamunge_status an_observe(an_state* s, const double* x, double* value) {
  DATAMUNGE_TRY(datamunge_optim_detail_score(s->function, x, s->n, value));
  ++s->calls;
  if (*value < s->best_value) {
    memcpy(s->best, x, s->n * sizeof(double));
    s->best_value = *value;
  }
  return DATAMUNGE_OK;
}

/** @brief Maps @p unit into the box, scores it and keeps a new record's unit coordinates. */
static datamunge_status an_evaluate(an_state* s, const double* unit, double* value) {
  const double record = s->best_value;
  size_t       j;
  for (j = 0; j < s->n; ++j) s->point[j] = an_lerp(s->lower[j], s->upper[j], unit[j]);
  DATAMUNGE_TRY(an_observe(s, s->point, value));
  if (*value < record) memcpy(s->best_unit, unit, s->n * sizeof(double));
  return DATAMUNGE_OK;
}

static datamunge_status an_validate(const datamunge_optim_AnnealingSearchOptions* o) {
  int geometric, valid = 0;
  if (!(isfinite(o->temperature) && o->temperature > 0 && o->proposal_scale > 0 && o->proposal_scale <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid annealing temperature or proposal scale");
  geometric = o->cooling > 0 && o->cooling <= 1;
  switch (o->method) {
    case DATAMUNGE_OPTIM_ANNEALING_REHEATING:
      valid = geometric && o->patience > 0;
      break;
    case DATAMUNGE_OPTIM_ANNEALING_TUNNELING:
      valid = geometric && isfinite(o->tunneling_strength) && o->tunneling_strength > 0;
      break;
    case DATAMUNGE_OPTIM_ANNEALING_TSALLIS:
      valid = o->visiting_q > 1 && o->visiting_q < 3 && isfinite(o->acceptance_q) && o->acceptance_q < 1;
      break;
    case DATAMUNGE_OPTIM_ANNEALING_VFSA:
      valid = isfinite(o->vfsa_cooling) && o->vfsa_cooling > 0 && o->probe_distance > 0 && o->probe_distance <= 1;
      break;
  }
  if (!valid) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid annealing method or controls");
  return DATAMUNGE_OK;
}

/** @brief The tunneling transform -expm1(-strength (value - record)). */
static long double an_tunnel(double value, double record, double strength) {
  return -expm1l(-strength * ((long double)value - record));
}

/** @brief Boltzmann (q == 1) or generalized q acceptance probability of an increase @p delta. */
static long double an_probability(long double delta, long double temperature, long double q) {
  long double scaled;
  if (delta <= 0) return 1;
  if (temperature <= 0) return 0;
  if (q == 1) return expl(-delta / temperature);
  scaled = (1 - q) * delta / temperature;
  if (scaled >= 1) return 0;
  return expl(log1pl(-scaled) / (1 - q));
}

/** @brief Ingber's normalized VFSA displacement in [-1, 1] from a unit uniform. */
static double an_vfsa_step(double uniform, double temperature) {
  double      sign;
  long double t, magnitude;
  if (temperature == 0) return 0;
  sign      = 2 * uniform - 1;
  t         = temperature;
  magnitude = t * expm1l(fabs(sign) * (log1pl(t) - logl(t)));
  return copysign((double)(magnitude < 1.0L ? magnitude : 1.0L), sign);
}

/** @brief Finite-difference sensitivities around a copy of the record and VFSA clock updates.
 *  @param scratch 2 n values (probe and the record copy); @p sensitivities n long doubles. */
static datamunge_status an_reanneal(an_state* s, double reference, const size_t* free_axes, size_t free_count,
                                    double* clocks, const datamunge_optim_AnnealingSearchOptions* o, double* scratch,
                                    long double* sensitivities) {
  const double exponent = 1.0 / (double)free_count;
  double*      probe    = scratch;
  double*      best     = scratch + s->n;
  long double  maximum  = 0;
  size_t       a;
  memcpy(best, s->best_unit, s->n * sizeof(double));
  for (a = 0; a < s->n; ++a) sensitivities[a] = 0;
  for (a = 0; a < free_count; ++a) {
    const size_t axis = free_axes[a];
    double       step, value_d = 0;
    long double  value;
    if (s->calls == o->evaluations) return DATAMUNGE_OK;
    memcpy(probe, best, s->n * sizeof(double));
    step        = best[axis] <= 0.5 ? o->probe_distance : -o->probe_distance;
    probe[axis] = an_clamp(probe[axis] + step, 0.0, 1.0);
    if (probe[axis] == best[axis]) continue;
    DATAMUNGE_TRY(an_evaluate(s, probe, &value_d));
    value               = value_d;
    sensitivities[axis] = fabsl((value - reference) / (probe[axis] - best[axis]));
    maximum             = maximum < sensitivities[axis] ? sensitivities[axis] : maximum;
  }
  if (!(maximum > 0 && isfinite(maximum))) return DATAMUNGE_OK;
  for (a = 0; a < free_count; ++a) {
    const size_t      axis      = free_axes[a];
    const long double log_ratio = sensitivities[axis] == 0 ? (long double)INFINITY
                                                           : logl(maximum) - logl(sensitivities[axis]);
    const double      cooled    = pow(clocks[axis], exponent);
    const long double shifted   = cooled - log_ratio / o->vfsa_cooling;
    const long double effective = 0.0L < shifted ? shifted : 0.0L;
    clocks[axis]                = (double)powl(effective, (long double)(1 / exponent));
  }
  return DATAMUNGE_OK;
}

datamunge_optim_AnnealingSearchOptions datamunge_optim_AnnealingSearchOptions_default(void) {
  datamunge_optim_AnnealingSearchOptions o;
  o.evaluations        = 1000;
  o.seed               = 42;
  o.method             = DATAMUNGE_OPTIM_ANNEALING_REHEATING;
  o.temperature        = 1;
  o.proposal_scale     = 0.2;
  o.cooling            = 0.98;
  o.patience           = 64;
  o.restart_every      = 3;
  o.tunneling_strength = 1;
  o.visiting_q         = 2.3;
  o.acceptance_q       = -5;
  o.vfsa_cooling       = 0.4;
  o.reanneal_every     = 32;
  o.probe_distance     = 0.001;
  return o;
}

/** @brief U(0, 1) as std::uniform_real_distribution(0, 1) maps it. */
static datamunge_status an_uniform(datamunge_random_Source* rng, double* out) {
  double u = 0;
  DATAMUNGE_TRY(datamunge_random_uniform01(rng, &u));
  *out = 0.0 + u * (1.0 - 0.0);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_AnnealingSearch_optimize(const datamunge_optim_AnnealingSearchOptions* o,
                                                          const datamunge_optim_ArbitraryFunction* function,
                                                          double* coordinates, size_t n, const double* lower,
                                                          size_t lower_size, const double* upper, size_t upper_size,
                                                          double* value) {
  const datamunge_optim_AnnealingMethod method = o->method;
  const int vfsa = method == DATAMUNGE_OPTIM_ANNEALING_VFSA, tsallis = method == DATAMUNGE_OPTIM_ANNEALING_TSALLIS;
  const int tunneling = method == DATAMUNGE_OPTIM_ANNEALING_TUNNELING;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            rng;
  an_state                           s;
  double *      block = NULL, *current, *trial, *clocks, *scratch, *swap;
  long double*  sensitivities = NULL;
  size_t*       free_axes     = NULL;
  size_t        free_count = 0, j, a, stale = 0, reheats = 0, proposals = 0;
  double        current_value = 0, temperature = o->temperature, inverse_dimension, df;
  int           restart = 0;
  datamunge_status st = DATAMUNGE_OK;

  DATAMUNGE_TRY(datamunge_optim_detail_validate_box(n, lower, lower_size, upper, upper_size, o->evaluations));
  DATAMUNGE_TRY(an_validate(o));
  if (n > SIZE_MAX / sizeof(long double) / 9)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "annealing search: out of memory");
  block         = (double*)datamunge_calloc(9 * n, sizeof(double));
  sensitivities = (long double*)datamunge_calloc(n, sizeof(long double));
  free_axes     = (size_t*)datamunge_calloc(n, sizeof(size_t));
  if (!block || !sensitivities || !free_axes) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "annealing search: out of memory");
    goto done;
  }
  s.point     = block;
  current     = block + n;
  s.best_unit = block + 2 * n;
  s.best      = block + 3 * n;
  trial       = block + 4 * n;
  clocks      = block + 5 * n;
  scratch     = block + 6 * n; /* 2 n */
  memcpy(s.point, coordinates, n * sizeof(double));
  st = datamunge_optim_detail_normalize_start(s.point, n, lower, upper, current);
  if (st != DATAMUNGE_OK) goto done;
  memcpy(s.best_unit, current, n * sizeof(double));
  s.function   = function;
  s.n          = n;
  s.lower      = lower;
  s.upper      = upper;
  s.calls      = 0;
  s.best_value = INFINITY;
  st           = an_observe(&s, s.point, &current_value);
  if (st != DATAMUNGE_OK) goto done;

  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);
  for (j = 0; j < n; ++j)
    if (lower[j] != upper[j]) free_axes[free_count++] = j;
  inverse_dimension = 1.0 / (double)(free_count > 1 ? free_count : 1);
  df                = tsallis ? (3 - o->visiting_q) / (o->visiting_q - 1) : 1;
  while (s.calls < o->evaluations) {
    double scale = o->proposal_scale, record, trial_value = 0;
    int    accept;
    memcpy(trial, current, n * sizeof(double));
    if (restart) {
      for (a = 0; a < free_count; ++a) {
        st = an_uniform(&rng, &trial[free_axes[a]]);
        if (st != DATAMUNGE_OK) goto done;
      }
      st = an_evaluate(&s, trial, &current_value);
      if (st != DATAMUNGE_OK) goto done;
      swap    = current;
      current = trial;
      trial   = swap;
      restart = 0;
      continue;
    }
    if (tsallis) {
      const double q_minus_one = o->visiting_q - 1;
      const double relative =
          expm1(q_minus_one * log(2.0)) / expm1(q_minus_one * log(2.0 + (double)proposals));
      double draw = 0, spread;
      temperature = o->temperature * relative;
      st          = datamunge_random_chi_squared_variate(&rng, df, &draw);
      if (st != DATAMUNGE_OK) goto done;
      spread = pow(relative, 1 / (3 - o->visiting_q));
      scale *= spread > 0 ? spread / sqrt((DBL_MIN < draw ? draw : DBL_MIN) * q_minus_one) : 0;
    } else if (vfsa) {
      temperature = o->temperature * exp(-o->vfsa_cooling * pow((double)proposals, inverse_dimension));
    }
    for (a = 0; a < free_count; ++a) {
      const size_t axis = free_axes[a];
      double       displacement;
      if (vfsa) {
        const double axis_temperature =
            o->proposal_scale * exp(-o->vfsa_cooling * pow(clocks[axis], inverse_dimension));
        double u = 0;
        st       = an_uniform(&rng, &u);
        if (st != DATAMUNGE_OK) goto done;
        displacement = an_vfsa_step(u, axis_temperature);
        clocks[axis] += 1;
      } else {
        double z = 0;
        st       = datamunge_random_normal(&rng, &z);
        if (st != DATAMUNGE_OK) goto done;
        displacement = scale * (0.0 + 1.0 * z);
      }
      trial[axis] = an_clamp(current[axis] + displacement, 0.0, 1.0);
    }
    record = s.best_value;
    st     = an_evaluate(&s, trial, &trial_value);
    if (st != DATAMUNGE_OK) goto done;
    ++proposals;
    accept = trial_value <= current_value;
    if (!accept) {
      double            u = 0;
      const long double delta =
          tunneling ? an_tunnel(trial_value, record, o->tunneling_strength) -
                          an_tunnel(current_value, record, o->tunneling_strength)
                    : (long double)trial_value - current_value;
      st = an_uniform(&rng, &u);
      if (st != DATAMUNGE_OK) goto done;
      accept = u < an_probability(delta, temperature, tsallis ? o->acceptance_q : 1.0);
    }
    if (accept) {
      swap          = current;
      current       = trial;
      trial         = swap;
      current_value = trial_value;
    }
    if (!tsallis && !vfsa) temperature *= o->cooling;
    if (method == DATAMUNGE_OPTIM_ANNEALING_REHEATING) {
      stale = trial_value < record ? 0 : stale + 1;
      if (stale >= o->patience) {
        temperature = o->temperature;
        stale       = 0;
        ++reheats;
        restart = o->restart_every != 0 && reheats % o->restart_every == 0;
      }
    } else if (vfsa && o->reanneal_every != 0 && proposals % o->reanneal_every == 0 && s.calls < o->evaluations &&
               free_count != 0) {
      st = an_reanneal(&s, s.best_value, free_axes, free_count, clocks, o, scratch, sensitivities);
      if (st != DATAMUNGE_OK) goto done;
    }
  }
  memcpy(coordinates, s.best, n * sizeof(double));
  *value = s.best_value;
done:
  datamunge_free(block);
  datamunge_free(sensitivities);
  datamunge_free(free_axes);
  return st;
}
