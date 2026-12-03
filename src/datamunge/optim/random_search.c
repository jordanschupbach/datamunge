/** @file random_search.c
 *  @brief Budgeted boxed design search and Solis-Wets (random_search.h). */
#include "boxed_search_detail.h"

#include <datamunge/base/alloc.h>
#include <datamunge/optim/random_search.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

/** @brief std::lerp for double, per the P0811R3 reference algorithm. */
static double rs_lerp(double a, double b, double t) {
  double x;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/** @brief std::clamp(v, lo, hi) as min(max(v, lo), hi). */
static double rs_clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief U(0, 1) as std::uniform_real_distribution(0, 1) maps it. */
static datamunge_status rs_uniform(datamunge_random_Source* rng, double* out) {
  double u = 0;
  DATAMUNGE_TRY(datamunge_random_uniform01(rng, &u));
  *out = 0.0 + u * (1.0 - 0.0);
  return DATAMUNGE_OK;
}

/** @brief The first @p dimension primes, ascending. */
static void rs_halton_bases(size_t dimension, size_t* bases) {
  size_t count = 0, candidate, i;
  for (candidate = 2; count < dimension; ++candidate) {
    int prime = 1;
    for (i = 0; i < count; ++i) {
      if (bases[i] > candidate / bases[i]) break;
      if (candidate % bases[i] == 0) {
        prime = 0;
        break;
      }
    }
    if (prime) bases[count++] = candidate;
  }
}

/** @brief Radical inverse of @p index in @p base. */
static double rs_radical_inverse(size_t index, size_t base) {
  const double inverse = 1.0 / (double)base;
  double       place = inverse, value = 0;
  while (index != 0) {
    value += place * (double)(index % base);
    place *= inverse;
    index /= base;
  }
  return value;
}

/** @brief Fixed-point bits of the Sobol generator. */
#define RS_SOBOL_BITS 53u

/** @brief Primitive-polynomial parameters of one Sobol dimension. */
typedef struct rs_sobol_parameters {
  unsigned degree;       /**< Degree of the primitive polynomial. */
  unsigned coefficients; /**< Packed interior coefficients. */
  unsigned initial[6];   /**< Initial odd numerators. */
} rs_sobol_parameters;

/** @brief First fifteen rows of the Joe-Kuo D(6) table, covering axes 2 through 16. */
static const rs_sobol_parameters rs_sobol_table[15] = {
    {1, 0, {1, 0, 0, 0, 0, 0}},        {2, 1, {1, 3, 0, 0, 0, 0}},         {3, 1, {1, 3, 1, 0, 0, 0}},
    {3, 2, {1, 1, 1, 0, 0, 0}},        {4, 1, {1, 1, 3, 3, 0, 0}},         {4, 4, {1, 3, 5, 13, 0, 0}},
    {5, 2, {1, 1, 5, 5, 17, 0}},       {5, 4, {1, 1, 5, 5, 5, 0}},         {5, 7, {1, 1, 7, 11, 19, 0}},
    {5, 11, {1, 1, 5, 1, 1, 0}},       {5, 13, {1, 1, 1, 3, 11, 0}},       {5, 14, {1, 3, 5, 5, 31, 0}},
    {6, 1, {1, 3, 3, 9, 7, 49}},       {6, 13, {1, 1, 1, 15, 21, 21}},     {6, 16, {1, 3, 1, 13, 27, 49}},
};

/** @brief Direction numbers (most significant first) of Sobol axis @p axis in [0, 15]. */
static void rs_sobol_directions(size_t axis, uint64_t* directions) {
  const rs_sobol_parameters* p;
  unsigned                   bit, lag;
  for (bit = 0; bit < RS_SOBOL_BITS; ++bit) directions[bit] = 0;
  if (axis == 0) {
    for (bit = 0; bit < RS_SOBOL_BITS; ++bit) directions[bit] = (uint64_t)1 << (RS_SOBOL_BITS - bit - 1);
    return;
  }
  p = &rs_sobol_table[axis - 1];
  for (bit = 0; bit < p->degree && bit < 6; ++bit) directions[bit] = (uint64_t)p->initial[bit] << (RS_SOBOL_BITS - bit - 1);
  for (bit = p->degree; bit < RS_SOBOL_BITS; ++bit) {
    const uint64_t first = directions[bit - p->degree];
    directions[bit]      = first ^ (first >> p->degree);
    for (lag = 1; lag < p->degree; ++lag)
      if ((p->coefficients >> (p->degree - lag - 1)) & 1U) directions[bit] ^= directions[bit - lag];
  }
}

/** @brief Number of trailing zero bits of a nonzero value. */
static unsigned rs_countr_zero(size_t value) {
  unsigned count = 0;
  while ((value & 1u) == 0) {
    value >>= 1;
    ++count;
  }
  return count;
}

datamunge_optim_RandomSearchOptions datamunge_optim_RandomSearchOptions_default(void) {
  datamunge_optim_RandomSearchOptions o;
  o.evaluations = 1000;
  o.seed        = 42;
  o.design      = DATAMUNGE_OPTIM_DESIGN_UNIFORM;
  return o;
}

datamunge_optim_SolisWetsOptions datamunge_optim_SolisWetsOptions_default(void) {
  datamunge_optim_SolisWetsOptions o;
  o.evaluations  = 1000;
  o.seed         = 42;
  o.initial_step = 0.2;
  return o;
}

datamunge_status datamunge_optim_RandomSearch_optimize(const datamunge_optim_RandomSearchOptions* o,
                                                       const datamunge_optim_ArbitraryFunction* function,
                                                       double* coordinates, size_t n, const double* lower,
                                                       size_t lower_size, const double* upper, size_t upper_size,
                                                       double* value) {
  const size_t evaluations = o->evaluations;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            rng;
  size_t *   strata = NULL, *bases = NULL, call, axis, i;
  double *   shifts = NULL, *point = NULL, *best = NULL, best_value = INFINITY;
  uint64_t * directions = NULL, *sobol = NULL;
  datamunge_status st = DATAMUNGE_OK;

  DATAMUNGE_TRY(datamunge_optim_detail_validate_box(n, lower, lower_size, upper, upper_size, evaluations));
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);
  switch (o->design) {
    case DATAMUNGE_OPTIM_DESIGN_UNIFORM:
      break;
    case DATAMUNGE_OPTIM_DESIGN_LATIN_HYPERCUBE:
      if (evaluations > SIZE_MAX / sizeof(size_t) / n)
        return datamunge_error(DATAMUNGE_NO_MEMORY, "random search: out of memory");
      strata = (size_t*)datamunge_alloc(n * evaluations * sizeof(size_t));
      if (!strata) return datamunge_error(DATAMUNGE_NO_MEMORY, "random search: out of memory");
      for (axis = 0; axis < n; ++axis) {
        size_t* row = strata + axis * evaluations;
        for (i = 0; i < evaluations; ++i) row[i] = i;
        for (i = evaluations; i > 1; --i) {
          uint64_t j = 0;
          size_t   t;
          st = datamunge_random_uniform_u64(&rng, 0, (uint64_t)(i - 1), &j);
          if (st != DATAMUNGE_OK) goto done;
          t          = row[i - 1];
          row[i - 1] = row[j];
          row[j]     = t;
        }
      }
      break;
    case DATAMUNGE_OPTIM_DESIGN_HALTON:
      bases  = (size_t*)datamunge_alloc(n * sizeof(size_t));
      shifts = (double*)datamunge_alloc(n * sizeof(double));
      if (!bases || !shifts) {
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "random search: out of memory");
        goto done;
      }
      rs_halton_bases(n, bases);
      for (axis = 0; axis < n; ++axis) {
        st = rs_uniform(&rng, &shifts[axis]);
        if (st != DATAMUNGE_OK) goto done;
      }
      break;
    case DATAMUNGE_OPTIM_DESIGN_SOBOL:
      if (n > 16 || (uint64_t)evaluations > ((uint64_t)1 << RS_SOBOL_BITS))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Sobol search supports up to 16 dimensions and 2^53 points");
      directions = (uint64_t*)datamunge_alloc(n * RS_SOBOL_BITS * sizeof(uint64_t));
      sobol      = (uint64_t*)datamunge_alloc(n * sizeof(uint64_t));
      if (!directions || !sobol) {
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "random search: out of memory");
        goto done;
      }
      for (axis = 0; axis < n; ++axis) {
        uint64_t word = 0;
        rs_sobol_directions(axis, directions + axis * RS_SOBOL_BITS);
        st = datamunge_random_next_u64(&rng, &word);
        if (st != DATAMUNGE_OK) goto done;
        sobol[axis] = word >> (64 - RS_SOBOL_BITS);
      }
      break;
    default:
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unknown random design");
  }
  point = (double*)datamunge_calloc(2 * n, sizeof(double));
  if (!point) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "random search: out of memory");
    goto done;
  }
  best = point + n;
  for (call = 0; call < evaluations; ++call) {
    double v = 0;
    for (axis = 0; axis < n; ++axis) {
      double unit = 0;
      switch (o->design) {
        case DATAMUNGE_OPTIM_DESIGN_UNIFORM:
          st = rs_uniform(&rng, &unit);
          break;
        case DATAMUNGE_OPTIM_DESIGN_LATIN_HYPERCUBE: {
          double u = 0;
          st       = rs_uniform(&rng, &u);
          unit     = ((double)strata[axis * evaluations + call] + u) / (double)evaluations;
          break;
        }
        case DATAMUNGE_OPTIM_DESIGN_HALTON:
          unit = rs_radical_inverse(call, bases[axis]) + shifts[axis];
          unit -= floor(unit);
          break;
        case DATAMUNGE_OPTIM_DESIGN_SOBOL:
          if (call != 0) sobol[axis] ^= directions[axis * RS_SOBOL_BITS + rs_countr_zero(call)];
          unit = ldexp((double)sobol[axis], -(int)RS_SOBOL_BITS);
          break;
      }
      if (st != DATAMUNGE_OK) goto done;
      point[axis] = rs_lerp(lower[axis], upper[axis], unit);
    }
    st = datamunge_optim_detail_score(function, point, n, &v);
    if (st != DATAMUNGE_OK) goto done;
    if (v < best_value) {
      best_value = v;
      memcpy(best, point, n * sizeof(double));
    }
  }
  memcpy(coordinates, best, n * sizeof(double));
  *value = best_value;
done:
  datamunge_free(strata);
  datamunge_free(bases);
  datamunge_free(shifts);
  datamunge_free(directions);
  datamunge_free(sobol);
  datamunge_free(point);
  return st;
}

datamunge_status datamunge_optim_SolisWets_optimize(const datamunge_optim_SolisWetsOptions* o,
                                                    const datamunge_optim_ArbitraryFunction* function,
                                                    double* coordinates, size_t n, const double* lower,
                                                    size_t lower_size, const double* upper, size_t upper_size,
                                                    double* value) {
  static const double signs[2] = {1.0, -1.0};
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            rng;
  double *best, *unit, *bias, *delta, *trial, *point, *swap, best_value = 0, step = o->initial_step;
  double* block;
  size_t  calls = 1, successes = 0, failures = 0, axis;
  datamunge_status st = DATAMUNGE_OK;

  DATAMUNGE_TRY(datamunge_optim_detail_validate_box(n, lower, lower_size, upper, upper_size, o->evaluations));
  if (!(o->initial_step > 0 && o->initial_step <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SolisWets initial_step must be in (0, 1]");
  if (n > SIZE_MAX / sizeof(double) / 6) return datamunge_error(DATAMUNGE_NO_MEMORY, "SolisWets: out of memory");
  block = (double*)datamunge_calloc(6 * n, sizeof(double));
  if (!block) return datamunge_error(DATAMUNGE_NO_MEMORY, "SolisWets: out of memory");
  best  = block;
  unit  = block + n;
  bias  = block + 2 * n;
  delta = block + 3 * n;
  trial = block + 4 * n;
  point = block + 5 * n;
  memcpy(best, coordinates, n * sizeof(double));
  st = datamunge_optim_detail_normalize_start(best, n, lower, upper, unit);
  if (st != DATAMUNGE_OK) goto done;
  st = datamunge_optim_detail_score(function, best, n, &best_value);
  if (st != DATAMUNGE_OK) goto done;
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);
  while (calls < o->evaluations) {
    int    improved = 0;
    size_t s;
    for (axis = 0; axis < n; ++axis) {
      if (upper[axis] == lower[axis]) {
        delta[axis] = 0;
      } else {
        double z = 0;
        st       = datamunge_random_normal(&rng, &z);
        if (st != DATAMUNGE_OK) goto done;
        delta[axis] = step * (0.0 + 1.0 * z) + bias[axis];
      }
    }
    for (s = 0; s < 2; ++s) {
      double v = 0;
      if (calls == o->evaluations) break;
      for (axis = 0; axis < n; ++axis) {
        trial[axis] = rs_clamp(unit[axis] + signs[s] * delta[axis], 0.0, 1.0);
        point[axis] = rs_lerp(lower[axis], upper[axis], trial[axis]);
      }
      st = datamunge_optim_detail_score(function, point, n, &v);
      if (st != DATAMUNGE_OK) goto done;
      ++calls;
      if (v < best_value) {
        best_value = v;
        memcpy(best, point, n * sizeof(double));
        for (axis = 0; axis < n; ++axis) bias[axis] = 0.2 * bias[axis] + 0.4 * (trial[axis] - unit[axis]);
        swap     = unit;
        unit     = trial;
        trial    = swap;
        improved = 1;
        break;
      }
    }
    if (improved) {
      failures = 0;
      if (++successes == 5) {
        step      = step * 2 < 1.0 ? step * 2 : 1.0;
        successes = 0;
      }
    } else {
      successes = 0;
      for (axis = 0; axis < n; ++axis) bias[axis] *= 0.5;
      if (++failures == 3) {
        step *= 0.5;
        failures = 0;
      }
    }
  }
  memcpy(coordinates, best, n * sizeof(double));
  *value = best_value;
done:
  datamunge_free(block);
  return st;
}
