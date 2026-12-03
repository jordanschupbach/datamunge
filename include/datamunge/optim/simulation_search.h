/** @file simulation_search.h
 *  @brief Selection of the best of a finite set of simulated candidates under a replication
 *         budget: OCBA allocation, Kim-Nelson indifference-zone screening, confidence racing and
 *         Friedman rank racing.
 *
 *  The caller's simulation is a callback that scores one replication of candidate i with a
 *  seed; screening methods share one seed per block of replications (common random numbers).
 *  Seeds come from an MT19937-64 engine seeded with the options' seed. A callback returns
 *  DATAMUNGE_OK, or a failure (set with datamunge_error()) that stops the search and is
 *  returned unchanged.
 *
 *  C++: datamunge/optim/simulation_search.hpp wraps this API
 *  (datamunge::optim::simulation_search).
 */
#ifndef DATAMUNGE_OPTIM_SIMULATION_SEARCH_H
#define DATAMUNGE_OPTIM_SIMULATION_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Allocation or screening policy (C++ `SimulationSearchMethod`). */
typedef enum datamunge_optim_SimulationSearchMethod {
  DATAMUNGE_OPTIM_SIMULATION_SEARCH_KIM_NELSON = 0,     /**< Sequential indifference-zone screening. */
  DATAMUNGE_OPTIM_SIMULATION_SEARCH_OCBA = 1,           /**< Optimal computing budget allocation. */
  DATAMUNGE_OPTIM_SIMULATION_SEARCH_CONFIDENCE_RACE = 2, /**< Time-uniform Hoeffding racing. */
  DATAMUNGE_OPTIM_SIMULATION_SEARCH_FRIEDMAN_RACE = 3   /**< Block rank tests with post-hoc screening. */
} datamunge_optim_SimulationSearchMethod;

/** @brief Controls (C++ `SimulationSearchOptions`; see its defaults). */
typedef struct datamunge_optim_SimulationSearchOptions {
  size_t evaluations;  /**< Positive replication budget, including the pilot. */
  uint64_t seed;       /**< Seed of the replication seed generator. */
  int method;          /**< A datamunge_optim_SimulationSearchMethod value. */
  size_t pilot;        /**< Initial complete blocks, at least two. */
  double alpha;        /**< Error level in (0, 0.5) for screening methods. */
  double indifference; /**< Finite positive indifference-zone width (Kim-Nelson). */
  double lower_loss;   /**< Known finite lower outcome bound (confidence racing). */
  double upper_loss;   /**< Known finite upper outcome bound (confidence racing). */
} datamunge_optim_SimulationSearchOptions;

/** @brief Per-candidate summary (C++ `SimulationEstimate`). */
typedef struct datamunge_optim_SimulationEstimate {
  size_t evaluations; /**< Observed replications of this candidate. */
  double mean;        /**< Sample mean, NaN when the candidate was never evaluated. */
  int active;         /**< Non-zero while the candidate remains eligible. */
} datamunge_optim_SimulationEstimate;

/** @brief Search result. Release with datamunge_optim_SimulationSearchResult_free(). */
typedef struct datamunge_optim_SimulationSearchResult {
  datamunge_optim_SimulationEstimate* estimates; /**< One per candidate, in index order. */
  size_t n_estimates;                            /**< Number of candidates. */
  int has_selected;                              /**< Whether @ref selected is set. */
  size_t selected;                               /**< Best sampled surviving candidate. */
  size_t evaluations;                            /**< Completed replication calls. */
  int screened_to_one;                           /**< A screening method stopped with one candidate. */
} datamunge_optim_SimulationSearchResult;

/** @brief Scores one replication of @p candidate with @p seed into @p out. */
typedef datamunge_status (*datamunge_optim_SimulationObjective)(void* userdata, size_t candidate, uint64_t seed,
                                                                double* out);

/** @brief Spends the replication budget on the candidates and selects the best.
 *  @param simulation Required objective.  @param userdata Passed to it.
 *  @param candidates Number of candidates (positive).
 *  @param options Controls.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Invalid simulation search objective or
 *          controls"); DATAMUNGE_DOMAIN_ERROR ("Simulation outcome must be finite and inside any
 *          configured bounds"); DATAMUNGE_NO_MEMORY; Friedman test errors; or a callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_optim_simulation_search(datamunge_optim_SimulationObjective simulation,
                                                                   void* userdata, size_t candidates,
                                                                   const datamunge_optim_SimulationSearchOptions* options,
                                                                   datamunge_optim_SimulationSearchResult* out);

/** @brief Releases the estimates of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_optim_SimulationSearchResult_free(datamunge_optim_SimulationSearchResult* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_SIMULATION_SEARCH_H */
