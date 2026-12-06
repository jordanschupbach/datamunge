/** @file halving_search.h
 *  @brief Hyperband and asynchronous successive halving for caller-owned trials.
 *  C++: halving_search.hpp. */
#ifndef DATAMUNGE_NN_HALVING_SEARCH_H
#define DATAMUNGE_NN_HALVING_SEARCH_H

#include <datamunge/base/status.h>

DATAMUNGE_C_BEGIN

/** @brief Start a trial at a zero-based candidate position.
 *  @param user Borrowed caller context.
 *  @param position Index of the fresh trial.
 *  @param id Receives a unique trial ID. ASHA IDs must be nonnegative.
 *  @return DATAMUNGE_OK, or a status that stops the search. */
typedef datamunge_status (*datamunge_nn_TrialStart)(void* user, int position, int* id);

/** @brief Advance a trial to a cumulative resource budget and observe its loss.
 *  @param user Borrowed caller context.
 *  @param id Trial ID returned by the start callback.
 *  @param resource Cumulative resource units.
 *  @param bracket Hyperband bracket, or zero for ASHA.
 *  @param time Virtual ASHA completion time, or -1 for the synchronous search.
 *  @param loss Receives the finite validation loss, with smaller values preferred.
 *  @return DATAMUNGE_OK, or a status that stops the search. */
typedef datamunge_status (*datamunge_nn_TrialAdvance)(
    void* user, int id, int resource, int bracket, double time, double* loss);

/** @brief Provide the virtual duration of a tranche in ASHA.
 *  @param user Borrowed caller context.
 *  @param id Trial ID returned by the start callback.
 *  @param additional Additional resource units for this tranche.
 *  @param elapsed Receives a finite positive virtual duration.
 *  @return DATAMUNGE_OK, or a status that stops the search. */
typedef datamunge_status (*datamunge_nn_TrialDuration)(void* user, int id, int additional, double* elapsed);

/** @brief Run three synchronous successive-halving brackets with budgets 1, 2 and 4.
 *  Scores are ranked by ascending loss and then by ascending trial ID.
 *  @param start Function starting each fresh trial.
 *  @param advance Function advancing each trial and producing its loss.
 *  @param user Borrowed context for both callbacks.
 *  @return DATAMUNGE_OK, an argument error, or the first callback failure.
 *  @see halving_search.hpp for a C++ example.
 *  @par References
 *  - Li et al. (2018), Hyperband. https://jmlr.org/papers/v18/16-558.html */
DATAMUNGE_C_API datamunge_status datamunge_nn_hyperband_search(
    datamunge_nn_TrialStart start, datamunge_nn_TrialAdvance advance, void* user);

/** @brief Simulate asynchronous successive halving with two logical workers.
 *  Worker zero wins time ties. Available promotions from higher rungs run first.
 *  Callbacks execute synchronously and retain responsibility for trial state.
 *  @param starts Nonnegative maximum number of fresh trials.
 *  @param start Function starting each fresh trial.
 *  @param advance Function advancing a trial and producing its loss at completion.
 *  @param duration Function calculating a tranche's duration at dispatch.
 *  @param user Borrowed context for all callbacks.
 *  @return DATAMUNGE_OK, an argument, extent or allocation error, or the first callback failure.
 *  @see halving_search.hpp for a C++ example.
 *  @par References
 *  - Li et al. (2020), A System for Massively Parallel Hyperparameter Tuning.
 *    https://arxiv.org/abs/1810.05934 */
DATAMUNGE_C_API datamunge_status datamunge_nn_asha_search(
    int starts, datamunge_nn_TrialStart start, datamunge_nn_TrialAdvance advance,
    datamunge_nn_TrialDuration duration, void* user);

DATAMUNGE_C_END
#endif
