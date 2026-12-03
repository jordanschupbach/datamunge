/** @file particle_swarm_variants.h
 *  @brief Evaluation-budgeted continuous particle swarm variants (bare bones, fully informed,
 *         comprehensive learning) in the unit box and binary (logit) particle swarm search.
 *
 *  Draws come from MT19937-64 seeded with the options' seed through the library samplers
 *  (random.h): uniform01() for initial positions, attraction weights and bits, normal() for
 *  bare-bones moves, bernoulli() for CLPSO learning and uniform_u64() for CLPSO tournaments.
 *  C++: datamunge/optim/particle_swarm_variants.hpp (ParticleSwarmSearch,
 *  binary_particle_swarm) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_PARTICLE_SWARM_VARIANTS_H
#define DATAMUNGE_OPTIM_PARTICLE_SWARM_VARIANTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/discrete_distribution_search.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Continuous update rule (C++ ParticleSwarmRule, same values). */
typedef enum datamunge_optim_ParticleSwarmRule {
  DATAMUNGE_OPTIM_SWARM_BARE_BONES             = 0, /**< Gaussian between personal and global best. */
  DATAMUNGE_OPTIM_SWARM_FULLY_INFORMED         = 1, /**< Attraction to all ring-neighbor bests. */
  DATAMUNGE_OPTIM_SWARM_COMPREHENSIVE_LEARNING = 2  /**< Per-axis tournament exemplars. */
} datamunge_optim_ParticleSwarmRule;

/** @brief Continuous swarm controls (C++ ParticleSwarmSearchOptions). */
typedef struct datamunge_optim_ParticleSwarmSearchOptions {
  size_t   evaluations; /**< Positive objective-call count including initialization. Default 1000. */
  uint64_t seed;        /**< MT19937-64 seed. Default 42. */
  datamunge_optim_ParticleSwarmRule rule; /**< Update rule. Default bare bones. */
  size_t population;     /**< Number of particles, at least three. Default 20. */
  double inertia;        /**< Velocity multiplier in [0, 1]. Default 0.7298. */
  double attraction;     /**< Finite positive acceleration. Default 1.49618. */
  double velocity_limit; /**< Maximum velocity in box widths, in (0, 1]. Default 0.5. */
  size_t ring_radius;    /**< Positive FIPS neighbors per side. Default 2. */
  size_t refresh_after;  /**< Positive stalled sweeps before refreshing CLPSO exemplars. Default 7. */
} datamunge_optim_ParticleSwarmSearchOptions;

/** @brief Binary swarm controls (C++ BinarySwarmOptions). */
typedef struct datamunge_optim_BinarySwarmOptions {
  size_t   evaluations;    /**< Positive objective-call count including initialization. Default 1000. */
  uint64_t seed;           /**< MT19937-64 seed. Default 42. */
  size_t   population;     /**< At least two particles. Default 20. */
  double   inertia;        /**< Logit carryover in [0, 1]. Default 0.7298. */
  double   cognitive;      /**< Finite nonnegative personal attraction. Default 1.49618. */
  double   social;         /**< Finite nonnegative swarm attraction. Default 1.49618. */
  double   velocity_limit; /**< Positive finite logit limit. Default 6. */
} datamunge_optim_BinarySwarmOptions;

/** @brief The documented defaults of datamunge_optim_ParticleSwarmSearchOptions. */
DATAMUNGE_C_API datamunge_optim_ParticleSwarmSearchOptions datamunge_optim_ParticleSwarmSearchOptions_default(void);

/** @brief The documented defaults of datamunge_optim_BinarySwarmOptions. */
DATAMUNGE_C_API datamunge_optim_BinarySwarmOptions datamunge_optim_BinarySwarmOptions_default(void);

/** @brief Minimizes @p function over the box [lower, upper] with synchronous swarm sweeps.
 *  @param coordinates Start (n values; clamped, evaluated and used as particle 0), overwritten
 *         with the earliest best point.  @param value Receives the best loss.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (the boxed-search errors, "Invalid continuous
 *          swarm controls"); DATAMUNGE_DOMAIN_ERROR ("Boxed search requires finite objective
 *          values"); DATAMUNGE_NO_MEMORY; or a callback's status (@p coordinates then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_ParticleSwarmSearch_optimize(
    const datamunge_optim_ParticleSwarmSearchOptions* options, const datamunge_optim_ArbitraryFunction* function,
    double* coordinates, size_t n, const double* lower, size_t lower_size, const double* upper, size_t upper_size,
    double* value);

/** @brief Binary particle swarm over {0, 1}^dimension with sigmoid logits.
 *  @param objective Loss callback (NULL is invalid).  @param user Passed to @p objective.
 *  @param dimension Positive bit count.  @param options Controls.
 *  @param out Receives the library-allocated best point (release with
 *         datamunge_optim_DiscreteDistributionResult_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Invalid binary swarm domain or options");
 *          DATAMUNGE_DOMAIN_ERROR ("Binary swarm loss must be finite"); DATAMUNGE_NO_MEMORY; or the
 *          objective's failure. */
DATAMUNGE_C_API datamunge_status datamunge_optim_binary_particle_swarm(
    datamunge_optim_CategoricalObjective objective, void* user, size_t dimension,
    const datamunge_optim_BinarySwarmOptions* options, datamunge_optim_DiscreteDistributionResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_PARTICLE_SWARM_VARIANTS_H */
