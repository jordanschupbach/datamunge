/** @file banker.h
 *  @brief Banker's algorithm for deadlock avoidance: safe sequences, request tests, safe
 *         sequence counting, deadlock detection and a random allocation simulator.
 *
 *  Matrices are row-major processes x resources (n x m); vectors have m entries.
 *
 *  C++: datamunge/algorithms/banker.hpp wraps this API.
 *
 *  Reference: Dijkstra (1965), Cooperating sequential processes (EWD123).
 */
#ifndef DATAMUNGE_ALGORITHMS_BANKER_H
#define DATAMUNGE_ALGORITHMS_BANKER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Allocation policy of the simulator. */
typedef enum datamunge_algorithms_AllocationPolicy {
  DATAMUNGE_ALGORITHMS_ALLOCATION_BANKER = 0,            /**< Grant only if the result is safe. */
  DATAMUNGE_ALGORITHMS_ALLOCATION_GRANT_IF_AVAILABLE = 1 /**< Grant whenever the units are free. */
} datamunge_algorithms_AllocationPolicy;

/** @brief Simulation totals. */
typedef struct datamunge_algorithms_AllocationRun {
  bool deadlocked;      /**< Whether the run ended in deadlock. */
  size_t steps;         /**< Scheduler steps taken. */
  size_t jobs_finished; /**< Jobs that reached their claim and released. */
  size_t grants;        /**< Unit requests granted. */
  size_t denials;       /**< Requests refused although the unit was free (banker only). */
  size_t blocked;       /**< Requests that waited because no unit was free. */
  double utilisation;   /**< Mean fraction of all units allocated. */
} datamunge_algorithms_AllocationRun;

/** @brief Safety algorithm: whether a safe sequence exists, and one such order.
 *  @param allocation n x m current allocation.
 *  @param max_demand n x m maximum claims.
 *  @param available m free units.
 *  @param n Processes.
 *  @param m Resource types.
 *  @param sequence Receives a safe order of the n processes (caller buffer of n; meaningful when safe).
 *  @param safe Receives the verdict.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_banker_safety(const int* allocation, const int* max_demand,
                                                                    const int* available, size_t n, size_t m,
                                                                    size_t* sequence, bool* safe);

/** @brief Whether granting @p request to @p process keeps the state safe.
 *  @param process The requesting process.
 *  @param request m requested units.
 *  @param allocation n x m allocation.
 *  @param max_demand n x m claims.
 *  @param available m free units.
 *  @param n Processes.
 *  @param m Resource types.
 *  @param out Receives the verdict.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("banker_request_grantable: process out of
 *          range" when m > 0 and process >= n); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_banker_request_grantable(size_t process, const int* request,
                                                                               const int* allocation,
                                                                               const int* max_demand,
                                                                               const int* available, size_t n,
                                                                               size_t m, bool* out);

/** @brief Number of distinct safe sequences (dynamic programming over subsets).
 *  @param allocation n x m allocation.
 *  @param max_demand n x m claims.
 *  @param available m free units.
 *  @param n Processes (at most 24).
 *  @param m Resource types.
 *  @param out Receives the count.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("banker_count_safe_sequences: at most 24
 *          processes"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_banker_count_safe_sequences(const int* allocation,
                                                                                  const int* max_demand,
                                                                                  const int* available, size_t n,
                                                                                  size_t m, uint64_t* out);

/** @brief Deadlock detection: processes whose outstanding requests can never be met.
 *  @param allocation n x m allocation.
 *  @param requests n x m outstanding requests.
 *  @param available m free units.
 *  @param n Processes.
 *  @param m Resource types.
 *  @param out Receives the deadlocked ids in increasing order (caller buffer of n).
 *  @param out_size Receives their number.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_deadlocked_processes(const int* allocation, const int* requests,
                                                                           const int* available, size_t n, size_t m,
                                                                           size_t* out, size_t* out_size);

/** @brief Random scheduler: jobs request one unit at a time (type weighted by units still
 *         needed) until they hold their claim, then release everything. Choices use
 *         datamunge_random_uniform_u64() over MT19937-64(seed).
 *  @param max_demand n x m claims (each in [0, total[j]]).
 *  @param total m unit totals.
 *  @param n Jobs.
 *  @param m Resource types.
 *  @param policy Grant policy.
 *  @param max_steps Step limit.
 *  @param seed Random seed.
 *  @param out Receives the totals.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("simulate_resource_allocation: claim
 *          exceeds total", "simulate_resource_allocation: need at least one process" when
 *          n is 0 and max_steps > 0); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_simulate_resource_allocation(
    const int* max_demand, const int* total, size_t n, size_t m, datamunge_algorithms_AllocationPolicy policy,
    size_t max_steps, uint64_t seed, datamunge_algorithms_AllocationRun* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BANKER_H */
