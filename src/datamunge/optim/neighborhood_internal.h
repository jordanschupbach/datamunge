/** @file neighborhood_internal.h
 *  @brief Private helpers shared by the neighborhood-search family's C sources
 *         (neighborhood_search, tabu_search, variable_neighborhood_search,
 *         large_neighborhood_search, discrete_replica_exchange). Not installed. */
#ifndef DATAMUNGE_SRC_OPTIM_NEIGHBORHOOD_INTERNAL_H
#define DATAMUNGE_SRC_OPTIM_NEIGHBORHOOD_INTERNAL_H

#include <datamunge/optim/neighborhood_search.h>

#include <math.h>
#include <string.h>

/** @brief Scores @p state, rejecting a nonfinite loss with DATAMUNGE_DOMAIN_ERROR(@p message). */
static inline datamunge_status nb_score(const datamunge_optim_NeighborhoodObjective* objective, const void* state,
                                        const char* message, double* out) {
  double value = 0;
  DATAMUNGE_TRY(objective->score(objective->user, state, &value));
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "%s", message);
  *out = value;
  return DATAMUNGE_OK;
}

/** @brief Replaces result->best with a copy of @p state (the old best is kept if the copy fails). */
static inline datamunge_status nb_set_best(datamunge_optim_NeighborhoodResult* result, const void* state,
                                           double value) {
  void* copy = NULL;
  DATAMUNGE_TRY(datamunge_optim_object_clone(&result->type, state, &copy));
  datamunge_optim_object_delete(&result->type, result->best);
  result->best = copy;
  result->value = value;
  return DATAMUNGE_OK;
}

/** @brief Uses @p rng, or seeds @p engine with @p seed and returns a source over it in @p own. */
static inline datamunge_random_Source* nb_stream(datamunge_random_Source* rng, uint64_t seed,
                                                 datamunge_random_MersenneTwister64* engine,
                                                 datamunge_random_Source* own) {
  if (rng) return rng;
  datamunge_random_MersenneTwister64_seed(engine, seed);
  *own = datamunge_random_MersenneTwister64_source(engine);
  return own;
}

/** @brief std::lerp for double, per the P0811R3 reference algorithm. */
static inline double nb_lerp(double a, double b, double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  {
    const double x = a + t * (b - a);
    return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
  }
}

/** @brief std::lerp for long double, per the P0811R3 reference algorithm. */
static inline long double nb_lerpl(long double a, long double b, long double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  {
    const long double x = a + t * (b - a);
    return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
  }
}

/** @brief Fills @p order with 0..n-1 and, when @p shuffle, permutes it by a Fisher-Yates pass over
 *         datamunge_random_uniform_u64() (replaces std::shuffle). */
static inline datamunge_status nb_descent_order(size_t* order, size_t n, int shuffle, datamunge_random_Source* rng) {
  size_t i;
  for (i = 0; i < n; ++i) order[i] = i;
  if (!shuffle) return DATAMUNGE_OK;
  for (i = n; i > 1; --i) {
    uint64_t pick = 0;
    size_t t;
    DATAMUNGE_TRY(datamunge_random_uniform_u64(rng, 0, (uint64_t)(i - 1), &pick));
    t = order[i - 1];
    order[i - 1] = order[(size_t)pick];
    order[(size_t)pick] = t;
  }
  return DATAMUNGE_OK;
}

#endif /* DATAMUNGE_SRC_OPTIM_NEIGHBORHOOD_INTERNAL_H */
