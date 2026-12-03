/** @file pso.h
 *  @brief Particle swarm optimization (global or ring topology) over a C objective callback.
 *
 *  C++: datamunge/optim/pso.hpp (class PSO) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_PSO_H
#define DATAMUNGE_OPTIM_PSO_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief PSO neighbourhood topologies (the C++ PSOOptions::topology strings). */
enum {
  DATAMUNGE_OPTIM_PSO_GLOBAL = 0, /**< "global": every particle follows the swarm best. */
  DATAMUNGE_OPTIM_PSO_RING = 1    /**< "ring": every particle follows its ring neighbourhood best. */
};

/** @brief PSO inertia schedules (the C++ PSOOptions::inertia_strategy strings). */
enum {
  DATAMUNGE_OPTIM_PSO_CONSTANT = 0,    /**< "constant": inertia_weight throughout. */
  DATAMUNGE_OPTIM_PSO_LINEAR_DECAY = 1 /**< "linear_decay": inertia_weight to final_inertia_weight. */
};

/** @brief PSO controls (the C++ PSOOptions, same defaults). */
typedef struct datamunge_optim_PSOOptions {
  size_t population_size;        /**< Particles, at least 2 (C++ default 40). */
  size_t max_iterations;         /**< Maximum swarm iterations (default 1000). */
  double inertia_weight;         /**< Initial or constant velocity carryover (default 0.7298). */
  double cognitive_coefficient;  /**< Attraction to the personal best (default 1.49618). */
  double social_coefficient;     /**< Attraction to the neighbourhood best (default 1.49618). */
  int topology;                  /**< DATAMUNGE_OPTIM_PSO_GLOBAL (default) or DATAMUNGE_OPTIM_PSO_RING. */
  size_t ring_neighbors;         /**< Ring neighbours on each side (default 2). */
  int inertia_strategy;          /**< DATAMUNGE_OPTIM_PSO_CONSTANT (default) or DATAMUNGE_OPTIM_PSO_LINEAR_DECAY. */
  double final_inertia_weight;   /**< Final carryover for linear decay (default 0.4). */
  double tolerance;              /**< Best-value change counted as stagnation (default 1e-10). */
  uint64_t seed;                 /**< MT19937-64 seed (default 42). */
} datamunge_optim_PSOOptions;

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_optim_PSOOptions datamunge_optim_PSOOptions_default(void);

/** @brief Minimizes @p function over the box [lower_bound, upper_bound].
 *
 *  Uniform draws come from datamunge_random_uniform01 on a MT19937-64 stream (the C++
 *  std::uniform_real_distribution draws differ). Stops after more than 20 consecutive
 *  stagnant iterations.
 *  @param options Controls.  @param function The objective (non-NULL callback).
 *  @param coordinates Initial guess (clamped into the box and used as member 0); on success
 *         overwritten with the best point found.  @param n Dimension.
 *  @param lower_bound Lower box ends.  @param lower_size Their count (must be @p n).
 *  @param upper_bound Upper box ends.  @param upper_size Their count (must be @p n).
 *  @param value Receives the best objective value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("PSO::optimize: coordinates must not be empty",
 *          "PSO::optimize: bound size must match coordinates size",
 *          "PSO::optimize: lower_bound must be < upper_bound in every dimension",
 *          "PSO::optimize: population_size must be at least 2",
 *          "PSO::optimize: topology must be 'global' or 'ring'",
 *          "PSO::optimize: inertia_strategy must be 'constant' or 'linear_decay'");
 *          DATAMUNGE_NO_MEMORY; or the callback's failure (coordinates are then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_PSO_optimize(const datamunge_optim_PSOOptions* options,
    const datamunge_optim_ArbitraryFunction* function, double* coordinates, size_t n, const double* lower_bound,
    size_t lower_size, const double* upper_bound, size_t upper_size, double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_PSO_H */
