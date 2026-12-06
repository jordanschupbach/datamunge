/** @file count_exploration.h
 *  @brief Density pseudo-counts, exploration bonuses and factorized categorical counts. */
#ifndef DATAMUNGE_RL_COUNT_EXPLORATION_H
#define DATAMUNGE_RL_COUNT_EXPLORATION_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <math.h>
#include <stdbool.h>
#ifdef __cplusplus
#include <cmath>
#endif

DATAMUNGE_C_BEGIN

/** @brief Recover a pre-observation count from a learning-positive density update.
 *  @param before Finite density in [0,1].
 *  @param after Finite density in [before,1]; a strict increase to 1 is inconsistent.
 *  @param count Receives the pseudo-count; an unchanged positive density yields infinity.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for inconsistent densities.
 *  @par Example
 *  @code{.c}
 *  double count;
 *  datamunge_rl_pseudo_count(.2, .3, &count);
 *  @endcode
 *  @par References
 *  Bellemare et al. (2016), Unifying Count-Based Exploration and Intrinsic Motivation.
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_pseudo_count(double before, double after, double* count);

/** @brief Scale the inverse-square-root pre-observation bonus.
 *  @param count Nonnegative finite count or positive infinity.
 *  @param beta Finite nonnegative scale.
 *  @param bonus Receives beta / sqrt(count + 1).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid inputs.
 *  @par Example
 *  @code{.c}
 *  double bonus;
 *  datamunge_rl_count_bonus(99, 1, &bonus); // 0.1
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_count_bonus(double count, double beta, double* bonus);

/** @brief Cardinality and starting offset in the flat count array. */
struct datamunge_rl_DensityFactor {
  size_t size;   /**< Number of categories. */
  size_t offset; /**< Count index of category zero. */
};

/** @brief Independent categorical counts with a shared symmetric prior.
 *  Initialize or copy into fresh storage and release with datamunge_rl_FactorizedDensity_free().
 *  Treat members as read-only outside the API. Concurrent mutation requires caller synchronization.
 */
typedef struct datamunge_rl_FactorizedDensity {
  struct datamunge_rl_DensityFactor* factors; /**< Owned cardinalities and offsets. */
  uint64_t*                          counts;  /**< Owned category counts. */
  size_t                             size;    /**< Number of factors. */
  uint64_t                           total;   /**< Number of observations. */
  double                             prior;   /**< Symmetric mass per category. */
} datamunge_rl_FactorizedDensity;

/** @brief Initialize independent nonempty categorical factors.
 *  @param out Fresh destination, unchanged on error.
 *  @param sizes Positive cardinalities in [1,1000000].
 *  @param prior Finite positive mass per category.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const int32_t sizes[] = {3, 3};
 *  datamunge_rl_FactorizedDensity density;
 *  datamunge_rl_FactorizedDensity_init(&density, datamunge_cvec_i32_of(sizes, 2), .5);
 *  datamunge_rl_FactorizedDensity_free(&density);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_FactorizedDensity_init(
    datamunge_rl_FactorizedDensity* out,
    datamunge_cvec_i32              sizes,
    double                          prior);

/** @brief Copy a density with independent storage.
 *  @param out Fresh destination, distinct from source and unchanged on error.
 *  @param source Initialized or zeroed density.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  datamunge_rl_FactorizedDensity copy;
 *  datamunge_rl_FactorizedDensity_copy(&copy, &density);
 *  datamunge_rl_FactorizedDensity_free(&copy);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_FactorizedDensity_copy(
    datamunge_rl_FactorizedDensity*       out,
    const datamunge_rl_FactorizedDensity* source);

/** @brief Release the owned factor and count arrays, then zero the density.
 *  @param density Initialized or zeroed density; NULL is ignored.
 *  @par Example
 *  See datamunge_rl_FactorizedDensity_init().
 */
DATAMUNGE_C_API void datamunge_rl_FactorizedDensity_free(datamunge_rl_FactorizedDensity* density);

/** @brief Read the posterior-predictive product without mutation.
 *  @param density The initialized density.
 *  @param features One category index per factor.
 *  @param probability Receives the product, including underflow to zero.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for shape or DATAMUNGE_OUT_OF_RANGE for
 * indices.
 *  @par Example
 *  @code{.c}
 *  const int32_t observation[] = {1, 2};
 *  double probability;
 *  datamunge_rl_FactorizedDensity_probability(&density, datamunge_cvec_i32_of(observation, 2),
 * &probability);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_FactorizedDensity_probability(
    const datamunge_rl_FactorizedDensity* density,
    datamunge_cvec_i32                    features,
    double*                               probability);

/** @brief Learn one observation and recover its pre-update pseudo-count.
 *  Features are validated before mutation. If the pseudo-count fails after a valid update,
 *  the observed counts remain committed.
 *  @param density The initialized density to update.
 *  @param features One category index per factor.
 *  @param count Receives the pre-update count, including infinity.
 *  @return As datamunge_rl_FactorizedDensity_probability(), plus DATAMUNGE_OVERFLOW at UInt64
 * exhaustion.
 *  @par Example
 *  @code{.c}
 *  const int32_t observation[] = {1, 2};
 *  double count;
 *  datamunge_rl_FactorizedDensity_observe(&density, datamunge_cvec_i32_of(observation, 2), &count);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_FactorizedDensity_observe(
    datamunge_rl_FactorizedDensity* density,
    datamunge_cvec_i32              features,
    double*                         count);

/** @brief Diagnostic for invalid density feature extents. */
#define DATAMUNGE_RL_DENSITY_SHAPE_ERROR "wrong number of density features"
/** @brief Diagnostic for an invalid category index. */
#define DATAMUNGE_RL_DENSITY_CATEGORY_ERROR "density feature outside its alphabet"
/** @brief Diagnostic when observation count is exhausted. */
#define DATAMUNGE_RL_DENSITY_OVERFLOW_ERROR "density count overflow"
/** @brief Diagnostic for an invalid exploration bonus request. */
#define DATAMUNGE_RL_COUNT_BONUS_ERROR "count and bonus scale must be nonnegative"

/** @brief Test a finite density or bonus scale. */
static inline bool datamunge_rl_count_finite(double value) {
#ifdef __cplusplus
  return std::isfinite(value);
#else
  return isfinite(value);
#endif
}

/** @brief Explain inconsistent input densities or return NULL for valid probabilities. */
static inline const char* datamunge_rl_pseudo_count_error(double before, double after) {
  if (!datamunge_rl_count_finite(before) || !datamunge_rl_count_finite(after) || before < 0 ||
      after > 1 || after < before)
    return "pseudo-count needs 0 <= rho <= rho_after <= 1";
  if (after == 1 && before < after)
    return "rho < rho_after = 1 has no consistent pseudo-count";
  return NULL;
}

/** @brief Evaluate a pseudo-count from already-validated densities. */
static inline double datamunge_rl_pseudo_count_value(double before, double after) {
  if (before == 0)
    return 0;
  if (after == before)
    return INFINITY;
  return before * (1 - after) / (after - before);
}

/** @brief Check a count and scale before calculating the exploration bonus. */
static inline bool datamunge_rl_count_bonus_valid(double count, double beta) {
  return count >= 0 && datamunge_rl_count_finite(beta) && beta >= 0;
}

/** @brief Evaluate the bonus for a validated count and scale. */
static inline double datamunge_rl_count_bonus_value(double count, double beta) {
  return beta / sqrt(count + 1);
}

/** @brief Check the category layout before reading or changing any count. */
static inline datamunge_status datamunge_rl_density_validate(
    const datamunge_rl_FactorizedDensity* density,
    datamunge_cvec_i32                    features) {
  if (!density || features.size != density->size || (features.size && !features.data))
    return DATAMUNGE_INVALID_ARGUMENT;
  for (size_t i = 0; i < features.size; ++i) {
    const int32_t index = datamunge_cvec_i32_get(features, i);
    if (index < 0 || (size_t)index >= density->factors[i].size)
      return DATAMUNGE_OUT_OF_RANGE;
  }
  return DATAMUNGE_OK;
}

/** @brief Multiply posterior-predictive probabilities in factor order for checked features. */
static inline double datamunge_rl_density_probability(
    const datamunge_rl_FactorizedDensity* density,
    datamunge_cvec_i32                    features) {
  double product = 1;
  for (size_t i = 0; i < features.size; ++i) {
    const struct datamunge_rl_DensityFactor f = density->factors[i];
    const size_t index = f.offset + (size_t)datamunge_cvec_i32_get(features, i);
    product *=
        (density->counts[index] + density->prior) / (density->total + density->prior * f.size);
  }
  return product;
}

/** @brief Both probabilities used to calculate an observation's pre-update pseudo-count. */
typedef struct datamunge_rl_DensityUpdate {
  double before; /**< Predictive probability before learning. */
  double after;  /**< Predictive probability after learning. */
} datamunge_rl_DensityUpdate;

/** @brief Learn one observation after checking its features and remaining UInt64 capacity. */
static inline datamunge_rl_DensityUpdate datamunge_rl_density_update(
    datamunge_rl_FactorizedDensity* density,
    datamunge_cvec_i32              features) {
  datamunge_rl_DensityUpdate update;
  update.before = datamunge_rl_density_probability(density, features);
  for (size_t i = 0; i < features.size; ++i) {
    const size_t index = density->factors[i].offset + (size_t)datamunge_cvec_i32_get(features, i);
    ++density->counts[index];
  }
  ++density->total;
  update.after = datamunge_rl_density_probability(density, features);
  return update;
}

DATAMUNGE_C_END
#endif
