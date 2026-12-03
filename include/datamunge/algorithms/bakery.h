/** @file bakery.h
 *  @brief Lamport's bakery algorithm: the service order of drawn tickets, a lock built from
 *         sequentially consistent atomic loads and stores, an exhaustive model checker of the
 *         protocol and a random-schedule simulator.
 *
 *  C++: datamunge/algorithms/bakery.hpp wraps this API.
 *
 *  Reference: Lamport (1974), A new solution of Dijkstra's concurrent programming problem, CACM 17(8).
 */
#ifndef DATAMUNGE_ALGORITHMS_BAKERY_H
#define DATAMUNGE_ALGORITHMS_BAKERY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief A thread's drawn ticket. */
typedef struct datamunge_algorithms_BakeryTicket {
  int number; /**< Ticket (0 means not requesting). */
  size_t id;  /**< Thread id (tie-breaker). */
} datamunge_algorithms_BakeryTicket;

/** @brief Opaque bakery lock. */
typedef struct datamunge_algorithms_BakeryLock datamunge_algorithms_BakeryLock;

/** @brief Phase of a process in the model (values match the C++ BakeryPhase). */
typedef enum datamunge_algorithms_BakeryPhase {
  DATAMUNGE_ALGORITHMS_BAKERY_IDLE = 0,     /**< Non-critical section. */
  DATAMUNGE_ALGORITHMS_BAKERY_DOORWAY = 1,  /**< Drawing a ticket. */
  DATAMUNGE_ALGORITHMS_BAKERY_WAITING = 2,  /**< Waiting for the smallest ticket. */
  DATAMUNGE_ALGORITHMS_BAKERY_CRITICAL = 3  /**< In the critical section. */
} datamunge_algorithms_BakeryPhase;

/** @brief Model options (C++ defaults: 2 processes, choosing flags on, ticket bound 6). */
typedef struct datamunge_algorithms_BakeryModelOptions {
  size_t processes;    /**< Number of processes. */
  bool use_choosing;   /**< Whether the doorway sets and waits on the choosing flags. */
  uint32_t max_ticket; /**< Ticket draws above this are not followed. */
} datamunge_algorithms_BakeryModelOptions;

/** @brief Longest action text of a step, including the terminator. */
#define DATAMUNGE_ALGORITHMS_BAKERY_ACTION_SIZE 96

/** @brief One atomic step of a schedule. */
typedef struct datamunge_algorithms_BakeryStep {
  size_t process;                                     /**< Which process moved. */
  char action[DATAMUNGE_ALGORITHMS_BAKERY_ACTION_SIZE]; /**< What it did, e.g. "number[1] = 1". */
} datamunge_algorithms_BakeryStep;

/** @brief Model-checking result. Release with datamunge_algorithms_BakeryCheck_free(). */
typedef struct datamunge_algorithms_BakeryCheck {
  uint64_t states;                                 /**< Distinct reachable states. */
  uint64_t transitions;                            /**< Atomic steps explored. */
  uint64_t cut_by_bound;                           /**< Ticket draws above the bound not followed. */
  bool mutual_exclusion;                           /**< false if two processes can be critical together. */
  size_t max_critical;                             /**< Most processes simultaneously critical. */
  datamunge_algorithms_BakeryStep* counterexample; /**< Shortest schedule reaching a violation (or NULL). */
  size_t counterexample_size;                      /**< Its length. */
} datamunge_algorithms_BakeryCheck;

/** @brief Random-schedule simulation. Release with datamunge_algorithms_BakerySimulation_free(). */
typedef struct datamunge_algorithms_BakerySimulation {
  size_t steps;       /**< Steps simulated. */
  size_t processes;   /**< Processes. */
  uint8_t* phase;     /**< steps x processes phases (datamunge_algorithms_BakeryPhase values). */
  uint32_t* number;   /**< steps x processes tickets. */
  size_t* entries;    /**< Critical-section entries per process. */
  size_t* order;      /**< Process ids in entry order. */
  size_t order_size;  /**< Length of order. */
  size_t violations;  /**< Steps with two or more processes critical. */
} datamunge_algorithms_BakerySimulation;

/** @brief Ids of the requesting tickets (number > 0) in (number, id) order.
 *  @param tickets The tickets.
 *  @param count Their number.
 *  @param out Receives the ids (caller buffer of @p count).
 *  @param out_size Receives the number of ids.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bakery_service_order(
    const datamunge_algorithms_BakeryTicket* tickets, size_t count, size_t* out, size_t* out_size);

/** @brief The next thread allowed in (smallest (number, id)), or SIZE_MAX if none requests.
 *  @param tickets The tickets.
 *  @param count Their number.
 *  @return The id. */
DATAMUNGE_C_API size_t datamunge_algorithms_bakery_next(const datamunge_algorithms_BakeryTicket* tickets, size_t count);

/** @brief Whether all requesting tickets have distinct (number, id) keys.
 *  @param tickets The tickets.
 *  @param count Their number.
 *  @param out Receives the verdict.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bakery_mutual_exclusion_holds(
    const datamunge_algorithms_BakeryTicket* tickets, size_t count, bool* out);

/** @brief Creates a lock for @p threads threads.
 *  @param threads Thread count (at least 1).
 *  @param out Receives the lock; release with datamunge_algorithms_BakeryLock_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("BakeryLock: need at least one thread"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_BakeryLock_create(size_t threads,
                                                                        datamunge_algorithms_BakeryLock** out);
/** @brief Releases a lock (NULL is accepted).  @param lock The lock. */
DATAMUNGE_C_API void datamunge_algorithms_BakeryLock_free(datamunge_algorithms_BakeryLock* lock);
/** @brief Acquires the lock for thread @p id (spins).
 *  @param lock The lock.
 *  @param id Thread id below size().
 *  @return DATAMUNGE_OK, or DATAMUNGE_OUT_OF_RANGE ("BakeryLock: thread id out of range"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_BakeryLock_lock(datamunge_algorithms_BakeryLock* lock, size_t id);
/** @brief Releases the lock held by thread @p id.
 *  @param lock The lock.
 *  @param id Thread id.
 *  @return DATAMUNGE_OK, or DATAMUNGE_OUT_OF_RANGE ("BakeryLock: thread id out of range"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_BakeryLock_unlock(datamunge_algorithms_BakeryLock* lock, size_t id);
/** @brief Thread count.  @param lock The lock.  @return The count. */
DATAMUNGE_C_API size_t datamunge_algorithms_BakeryLock_size(const datamunge_algorithms_BakeryLock* lock);
/** @brief Largest ticket drawn so far.  @param lock The lock.  @return The ticket. */
DATAMUNGE_C_API uint64_t datamunge_algorithms_BakeryLock_max_ticket(const datamunge_algorithms_BakeryLock* lock);

/** @brief Explores every interleaving of the protocol's atomic steps (breadth first).
 *  @param options Model options (1 to 4 processes, max_ticket 1 to 200).
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("bakery_model_check: processes must be 1 to 4",
 *          "bakery_model_check: max_ticket must be 1 to 200"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bakery_model_check(
    const datamunge_algorithms_BakeryModelOptions* options, datamunge_algorithms_BakeryCheck* out);

/** @brief Runs a random schedule: each step moves one process chosen uniformly with
 *         datamunge_random_uniform_u64() over MT19937-64(seed).
 *  @param options Model options (1 to 64 processes).
 *  @param steps Steps to simulate.
 *  @param seed Random seed.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("bakery_simulate: processes must be 1 to 64"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bakery_simulate(
    const datamunge_algorithms_BakeryModelOptions* options, size_t steps, uint64_t seed,
    datamunge_algorithms_BakerySimulation* out);

/** @brief Releases a check result (NULL is accepted).  @param check The result. */
DATAMUNGE_C_API void datamunge_algorithms_BakeryCheck_free(datamunge_algorithms_BakeryCheck* check);
/** @brief Releases a simulation (NULL is accepted).  @param simulation The result. */
DATAMUNGE_C_API void datamunge_algorithms_BakerySimulation_free(datamunge_algorithms_BakerySimulation* simulation);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BAKERY_H */
