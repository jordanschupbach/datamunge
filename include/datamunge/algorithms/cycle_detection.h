/** @file cycle_detection.h
 *  @brief Constant-state Brent and Floyd cycle finding with exact work counts and chronological
 *         traces, plus orbit and decimal digit-square helpers.
 *
 *  C++: datamunge/algorithms/cycle_detection.hpp wraps this API (datamunge::algorithms::
 *  brent_cycle_detection, floyd_cycle_detection, *_cycle_work, *_cycle_trace, quadratic_cycle_step,
 *  iterate_states, rho_successors, sum_squared_decimal_digits, is_happy_number).
 *
 *  References: Brent (1980), An improved Monte Carlo factorization algorithm, BIT 20, 176-184;
 *  Knuth, The Art of Computer Programming vol. 2, section 3.1, exercise 6 (Floyd).
 */
#ifndef DATAMUNGE_ALGORITHMS_CYCLE_DETECTION_H
#define DATAMUNGE_ALGORITHMS_CYCLE_DETECTION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Deterministic transition: writes f(@p x) to @p out; a non-OK status stops the detector. */
typedef datamunge_status (*datamunge_algorithms_cycle_fn)(void* user, uint64_t x, uint64_t* out);

/** @brief Detector phase. */
typedef enum datamunge_algorithms_CyclePhase {
  DATAMUNGE_ALGORITHMS_CYCLE_DETECT = 0,  /**< Brent blocks or Floyd meeting search. */
  DATAMUNGE_ALGORITHMS_CYCLE_ALIGN = 1,   /**< Brent advances one pointer lambda steps. */
  DATAMUNGE_ALGORITHMS_CYCLE_LOCATE = 2,  /**< Both pointers advance to find mu. */
  DATAMUNGE_ALGORITHMS_CYCLE_MEASURE = 3  /**< Floyd walks the cycle to find lambda. */
} datamunge_algorithms_CyclePhase;

/** @brief Least period lambda and least cycle-entry index mu. */
typedef struct datamunge_algorithms_CycleResult {
  size_t lambda; /**< Period. */
  size_t mu;     /**< Entry index. */
} datamunge_algorithms_CycleResult;

/** @brief Cycle, entry state and exact call/comparison counts. */
typedef struct datamunge_algorithms_CycleWork {
  datamunge_algorithms_CycleResult result; /**< Period and entry index. */
  uint64_t entry;                          /**< f^mu(x0). */
  size_t evaluations;                      /**< Completed transition calls. */
  size_t detection_evaluations;            /**< Calls in the detect phase. */
  size_t alignment_evaluations;            /**< Calls in Brent's align phase. */
  size_t entry_evaluations;                /**< Calls in the locate phase. */
  size_t period_evaluations;               /**< Calls in Floyd's measure phase. */
  size_t comparisons;                      /**< State equality tests. */
} datamunge_algorithms_CycleWork;

/** @brief One Brent state after a movement, phase entry or checkpoint. */
typedef struct datamunge_algorithms_BrentCycleStep {
  datamunge_algorithms_CyclePhase phase; /**< Phase. */
  uint64_t reference;                    /**< Reference (rear) state. */
  uint64_t runner;                       /**< Moving (front) state. */
  size_t reference_index;                /**< Orbit index of reference. */
  size_t runner_index;                   /**< Orbit index of runner. */
  size_t power;                          /**< Detection block length (0 later). */
  size_t offset;                         /**< Phase progress. */
  size_t evaluations;                    /**< Completed calls at this state. */
  bool checkpoint;                       /**< A no-call reference copy and block doubling. */
} datamunge_algorithms_BrentCycleStep;

/** @brief Brent work and states. Release with datamunge_algorithms_BrentCycleTrace_free(). */
typedef struct datamunge_algorithms_BrentCycleTrace {
  datamunge_algorithms_CycleWork work;        /**< Summary. */
  datamunge_algorithms_BrentCycleStep* steps; /**< Chronological states. */
  size_t step_count;                          /**< Number of states. */
} datamunge_algorithms_BrentCycleTrace;

/** @brief One Floyd pair before its equality test. */
typedef struct datamunge_algorithms_FloydCycleStep {
  datamunge_algorithms_CyclePhase phase; /**< Phase. */
  uint64_t tortoise;                     /**< Slow/reference state. */
  uint64_t hare;                         /**< Fast/moving state. */
  size_t tortoise_index;                 /**< Orbit index of tortoise. */
  size_t hare_index;                     /**< Orbit index of hare. */
  size_t progress;                       /**< Detection t, candidate mu or candidate lambda. */
  size_t evaluations;                    /**< Completed calls before the comparison. */
  bool phase_entry;                      /**< First pair of its phase. */
} datamunge_algorithms_FloydCycleStep;

/** @brief Floyd work and pairs. Release with datamunge_algorithms_FloydCycleTrace_free(). */
typedef struct datamunge_algorithms_FloydCycleTrace {
  datamunge_algorithms_CycleWork work;        /**< Summary. */
  datamunge_algorithms_FloydCycleStep* steps; /**< Chronological pairs. */
  size_t step_count;                          /**< Number of pairs. */
} datamunge_algorithms_FloydCycleTrace;

/** @brief Brent's power-of-two block method.
 *  @param x0 Start state.
 *  @param f Transition (NULL is an error).
 *  @param user Transition data.
 *  @param max_evaluations Call budget; zero disables it.
 *  @param out Receives the work.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("cycle detection: empty transition");
 *          DATAMUNGE_RUNTIME_ERROR ("cycle evaluation budget exhausted"); DATAMUNGE_OVERFLOW
 *          ("cycle evaluations exceed size_t", "cycle counter exceeds size_t", "Brent block length
 *          exceeds size_t"); or a callback status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_brent_cycle_work(uint64_t x0, datamunge_algorithms_cycle_fn f,
                                                                       void* user, size_t max_evaluations,
                                                                       datamunge_algorithms_CycleWork* out);

/** @brief Floyd's meeting, entry-location and period-measurement phases.
 *  @param x0 Start state.
 *  @param f Transition.
 *  @param user Transition data.
 *  @param max_evaluations Call budget; zero disables it.
 *  @param out Receives the work.
 *  @return As datamunge_algorithms_brent_cycle_work(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_floyd_cycle_work(uint64_t x0, datamunge_algorithms_cycle_fn f,
                                                                       void* user, size_t max_evaluations,
                                                                       datamunge_algorithms_CycleWork* out);

/** @brief Brent's method with every state recorded.
 *  @param x0 Start state.
 *  @param f Transition.
 *  @param user Transition data.
 *  @param max_evaluations Call budget; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_brent_cycle_work(), plus DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_brent_cycle_trace(uint64_t x0, datamunge_algorithms_cycle_fn f,
                                                                        void* user, size_t max_evaluations,
                                                                        datamunge_algorithms_BrentCycleTrace* out);

/** @brief Releases a Brent trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BrentCycleTrace_free(datamunge_algorithms_BrentCycleTrace* trace);

/** @brief Floyd's method with every pair recorded.
 *  @param x0 Start state.
 *  @param f Transition.
 *  @param user Transition data.
 *  @param max_evaluations Call budget; zero disables it.
 *  @param max_records Row cap checked before each pair; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_floyd_cycle_work(), plus DATAMUNGE_LENGTH_ERROR ("Floyd trace row
 *          cap exhausted") and DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_floyd_cycle_trace(uint64_t x0, datamunge_algorithms_cycle_fn f,
                                                                        void* user, size_t max_evaluations,
                                                                        size_t max_records,
                                                                        datamunge_algorithms_FloydCycleTrace* out);

/** @brief Releases a Floyd trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_FloydCycleTrace_free(datamunge_algorithms_FloydCycleTrace* trace);

/** @brief (state^2 + constant) mod modulus, computed exactly.
 *  @param state State.
 *  @param modulus Positive modulus.
 *  @param constant Additive constant.
 *  @param out Receives the residue.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("quadratic cycle step: modulus must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_quadratic_cycle_step(uint64_t state, uint64_t modulus,
                                                                           uint64_t constant, uint64_t* out);

/** @brief x0, f(x0), ... (count states, count-1 calls).
 *  @param x0 Start state.
 *  @param f Transition.
 *  @param user Transition data.
 *  @param count Number of states.
 *  @param out Buffer of @p count states.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("cycle detection: empty transition", only when a
 *          call is needed); or a callback status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_iterate_states(uint64_t x0, datamunge_algorithms_cycle_fn f,
                                                                     void* user, size_t count, uint64_t* out);

/** @brief Successor table of a rho with tail @p mu and cycle @p lambda (next[i] = i+1, last -> mu).
 *  @param mu Tail length.
 *  @param lambda Positive period.
 *  @param out Receives mu+lambda successors (library-allocated, release with datamunge_free()).
 *  @param count Receives mu+lambda.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("rho period must be positive"); DATAMUNGE_OVERFLOW
 *          ("rho state count exceeds size_t"); DATAMUNGE_LENGTH_ERROR ("cannot create std::vector larger
 *          than max_size()", above PTRDIFF_MAX bytes); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rho_successors(size_t mu, size_t lambda, uint64_t** out,
                                                                     size_t* count);

/** @brief Sum of the squares of the decimal digits of @p value.
 *  @param value Value.
 *  @return The sum (0 maps to 0). */
DATAMUNGE_C_API uint64_t datamunge_algorithms_sum_squared_decimal_digits(uint64_t value);

/** @brief Whether @p value reaches 1 under repeated digit-square summation (0 is not happy).
 *  @param value Value.
 *  @param out Receives the answer.
 *  @return DATAMUNGE_OK (errors only from counter overflow). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_is_happy_number(uint64_t value, bool* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CYCLE_DETECTION_H */
