/** @file path_relink.h
 *  @brief Budgeted greedy path relinking between two complete discrete solutions over type-erased
 *         states.
 *
 *  States and moves follow the neighborhood-search interface of neighborhood_search.h. The moves
 *  toward the guide come from a datamunge_optim_NeighborhoodScan opened with index 0 on the current
 *  path endpoint; the guide is not passed to the scan, so its user data carries it. Distances are
 *  integers reported as a magnitude and a sign, which reproduces comparisons of any signed or
 *  unsigned integer type up to 64 bits. The random stream is the caller's datamunge_random_Source,
 *  or MT19937-64 seeded with @p seed when NULL; it is only handed to the scan.
 *
 *  C++: datamunge/optim/path_relink.hpp (path_relink) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_PATH_RELINK_H
#define DATAMUNGE_OPTIM_PATH_RELINK_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/neighborhood_search.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Discrete distance between two states. */
typedef struct datamunge_optim_PathRelinkDistance {
  /** @brief Writes the distance from @p from to @p to as its magnitude and whether it is negative
   *         (*negative nonzero; all negative distances compare alike: below every nonnegative one). */
  datamunge_status (*distance)(void* user, const void* from, const void* to, uint64_t* magnitude, int* negative);
  void* user; /**< Passed to distance. */
} datamunge_optim_PathRelinkDistance;

/** @brief Relinks @p *current toward @p guide under an existing budget (C++ detail::relink): while the
 *         distance is positive and the budget allows, scores every scanned move that strictly reduces the
 *         distance and moves to the lowest-loss one (first on ties), even when worse than the current
 *         state. Each score call increments budget->evaluations and replaces budget->best when strictly
 *         lower than budget->value; each step increments budget->accepted.
 *  @param current In/out: an object of budget->type (allocated as by datamunge_optim_object_clone()),
 *         replaced by the path endpoint.
 *  @param guide Borrowed guide.  @param objective Loss.  @param distance Metric.
 *  @param scan Moves of the current endpoint (index 0).  @param cap Evaluation cap of the budget.
 *  @param rng Random source handed to the scan.  @param budget In/out incumbent and counts.
 *  @param reached Receives 1 if the endpoint ended at distance zero, else 0.
 *  @return DATAMUNGE_OK; DATAMUNGE_DOMAIN_ERROR ("Neighborhood loss must be finite"); a callback's
 *          status; DATAMUNGE_NO_MEMORY. On failure *current is still a valid object. */
DATAMUNGE_C_API datamunge_status datamunge_optim_relink(void** current, const void* guide,
                                                        const datamunge_optim_NeighborhoodObjective* objective,
                                                        const datamunge_optim_PathRelinkDistance* distance,
                                                        const datamunge_optim_NeighborhoodScan* scan, size_t cap,
                                                        datamunge_random_Source* rng,
                                                        datamunge_optim_NeighborhoodResult* budget, int* reached);

/** @brief Greedily relinks a feasible solution toward a guide. The start is scored once; the guide is
 *         scored only when reached by an evaluated move. The stop is NO_MOVE when budget remains.
 *  @param state_type State type.  @param initial Borrowed start.  @param guide Borrowed guide.
 *  @param objective Loss.  @param distance Metric (zero identifies the guide).
 *  @param scan Moves of the current endpoint toward the guide (index 0).
 *  @param evaluations Positive call budget, including the start.  @param seed Seed of the default stream.
 *  @param rng Random source, or NULL for MT19937-64(seed).  @param out Receives the result.
 *  @param reached_guide Receives 1 if the path ended at distance zero, else 0.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Path relinking requires a positive budget");
 *          DATAMUNGE_DOMAIN_ERROR ("Neighborhood loss must be finite"); a callback's status;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_path_relink(
    const datamunge_optim_ObjectType* state_type, const void* initial, const void* guide,
    const datamunge_optim_NeighborhoodObjective* objective, const datamunge_optim_PathRelinkDistance* distance,
    const datamunge_optim_NeighborhoodScan* scan, size_t evaluations, uint64_t seed, datamunge_random_Source* rng,
    datamunge_optim_NeighborhoodResult* out, int* reached_guide);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_PATH_RELINK_H */
