/** @file resource_search.h
 *  @brief Resource-aware trial promotion: successive halving, Hyperband and ASHA (Li et al. 2018,
 *         2020) under a shared additive resource budget.
 *
 *  Trial state lives with the caller: a start callback initialises a fresh trial with its seed,
 *  an advance callback trains it from one cumulative fidelity to another and returns its
 *  validation loss. Callbacks return DATAMUNGE_OK, or a failure (set with datamunge_error())
 *  that stops the search and is returned unchanged.
 *
 *  C++: datamunge/optim/resource_search.hpp wraps this API (datamunge::optim::resource_search).
 */
#ifndef DATAMUNGE_OPTIM_RESOURCE_SEARCH_H
#define DATAMUNGE_OPTIM_RESOURCE_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Trial-start and promotion schedule. */
typedef enum datamunge_optim_ResourceSearchMethod {
  DATAMUNGE_OPTIM_RESOURCE_SEARCH_SUCCESSIVE_HALVING = 0, /**< One synchronous bracket. */
  DATAMUNGE_OPTIM_RESOURCE_SEARCH_HYPERBAND = 1,          /**< Brackets at different starting fidelities. */
  DATAMUNGE_OPTIM_RESOURCE_SEARCH_ASHA = 2                /**< Logical asynchronous workers. */
} datamunge_optim_ResourceSearchMethod;

/** @brief Rung levels, trial limits and the global resource cap (see the C++ defaults). */
typedef struct datamunge_optim_ResourceSearchOptions {
  int method;              /**< A datamunge_optim_ResourceSearchMethod value. */
  size_t resource_budget;  /**< Positive cap on total added resource. */
  size_t trials;           /**< Positive cap on fresh trials. */
  size_t minimum_resource; /**< Positive cumulative resource of the first rung. */
  size_t maximum_resource; /**< Maximum cumulative resource, at least the minimum. */
  size_t reduction;        /**< Promotion factor, at least two. */
  size_t workers;          /**< Positive number of logical ASHA workers. */
  uint64_t seed;           /**< Seed of the MT19937-64 trial-seed generator. */
  size_t trace_limit;      /**< Completion events to retain; zero disables the trace. */
} datamunge_optim_ResourceSearchOptions;

/** @brief Completion of one trial tranche. */
typedef struct datamunge_optim_ResourceObservation {
  size_t trial;      /**< Fresh trial identifier, from zero. */
  size_t previous;   /**< Cumulative fidelity before the tranche. */
  size_t resource;   /**< Cumulative fidelity after the tranche. */
  size_t bracket;    /**< Hyperband bracket index; zero otherwise. */
  double loss;       /**< Finite validation loss to minimise. */
  double completion; /**< Simulated ASHA completion time, or -1 for synchronous runs. */
} datamunge_optim_ResourceObservation;

/** @brief Search result. Release with datamunge_optim_ResourceSearchResult_free(). */
typedef struct datamunge_optim_ResourceSearchResult {
  int has_best;                                /**< Whether @p best is set. */
  datamunge_optim_ResourceObservation best;    /**< Lowest loss at the highest evaluated fidelity. */
  size_t consumed;                             /**< Total incremental resource of completed tranches. */
  size_t starts;                               /**< Fresh trials initialised. */
  size_t evaluations;                          /**< Completed advance callbacks. */
  datamunge_optim_ResourceObservation* trace;  /**< At most trace_limit chronological completions. */
  size_t trace_size;                           /**< Number of trace entries. */
} datamunge_optim_ResourceSearchResult;

/** @brief Initialises fresh trial @p trial with its derived @p seed. */
typedef datamunge_status (*datamunge_optim_StartTrial)(void* userdata, size_t trial, uint64_t seed);
/** @brief Advances @p trial from cumulative fidelity @p previous to @p target; writes the loss. */
typedef datamunge_status (*datamunge_optim_AdvanceTrial)(void* userdata, size_t trial, size_t previous, size_t target,
                                                         double* loss);
/** @brief Simulated duration of @p extra resource on @p trial (ASHA only). */
typedef datamunge_status (*datamunge_optim_TrialDuration)(void* userdata, size_t trial, size_t extra, double* elapsed);

/** @brief Allocates increasing fidelity to trials under the budget and trial caps.
 *  @param start Required trial initialiser.  @param advance Required trial advancement.
 *  @param duration Optional ASHA duration (NULL: the incremental resource is the elapsed time).
 *  @param userdata Passed to every callback.
 *  @param options Controls.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("Invalid resource search callbacks or
 *          controls"), DATAMUNGE_DOMAIN_ERROR ("Nonfinite resource search loss", "Invalid virtual
 *          ASHA duration"), DATAMUNGE_NO_MEMORY or a callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_optim_resource_search(datamunge_optim_StartTrial start,
                                                                 datamunge_optim_AdvanceTrial advance,
                                                                 datamunge_optim_TrialDuration duration,
                                                                 void* userdata,
                                                                 const datamunge_optim_ResourceSearchOptions* options,
                                                                 datamunge_optim_ResourceSearchResult* out);

/** @brief Releases the trace of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_optim_ResourceSearchResult_free(datamunge_optim_ResourceSearchResult* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_RESOURCE_SEARCH_H */
