/** @file chakravala.h
 *  @brief Chakravala cyclic method for the Pell equation x^2 - N y^2 = 1, with update records.
 *
 *  Starts at (floor(sqrt N), 1, k); each update picks the positive multiplier m with
 *  b m = -a (mod |k|) minimising |m^2 - N| (smaller on ties) and composes
 *  (a, b, k) -> ((a m + N b) / |k|, (a + b m) / |k|, (m^2 - N) / k). Square N yields the
 *  not-found sentinel. Requires the __int128 extension (GCC, Clang), like the C++ API.
 *
 *  C++: datamunge/algorithms/chakravala.hpp wraps this API.
 *
 *  Reference: Bhaskara II (1150), Bijaganita; Selenius (1975), Rationale of the chakravala process
 *  of Jayadeva and Bhaskara II, Historia Mathematica 2(2).
 */
#ifndef DATAMUNGE_ALGORITHMS_CHAKRAVALA_H
#define DATAMUNGE_ALGORITHMS_CHAKRAVALA_H

#include <datamunge/algorithms/integer_arithmetic.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Fundamental solution, or the not-found sentinel (zeros). */
typedef struct datamunge_algorithms_PellSolution {
  datamunge_algorithms_int128 x; /**< Positive fundamental x on success. */
  datamunge_algorithms_int128 y; /**< Positive fundamental y on success. */
  bool found;                    /**< True only on success. */
} datamunge_algorithms_PellSolution;

/** @brief Cyclic triple (a, b, k) with a^2 - N b^2 = k. */
typedef struct datamunge_algorithms_ChakravalaState {
  datamunge_algorithms_int128 a; /**< x-like coordinate. */
  datamunge_algorithms_int128 b; /**< y-like coordinate. */
  datamunge_algorithms_int128 k; /**< Signed auxiliary norm. */
} datamunge_algorithms_ChakravalaState;

/** @brief Congruence class, candidates and selected multiplier of one update. */
typedef struct datamunge_algorithms_ChakravalaChoice {
  uint64_t modulus;                         /**< |k|. */
  uint64_t residue;                         /**< Least nonnegative m with b m = -a mod |k|. */
  uint64_t below;                           /**< Lower positive candidate, or zero. */
  uint64_t above;                           /**< Upper positive candidate. */
  datamunge_algorithms_uint128 below_error; /**< |below^2 - N|, or zero. */
  datamunge_algorithms_uint128 above_error; /**< |above^2 - N|. */
  uint64_t chosen;                          /**< Minimum-error multiplier, smaller on ties. */
} datamunge_algorithms_ChakravalaChoice;

/** @brief One update. */
typedef struct datamunge_algorithms_ChakravalaStep {
  datamunge_algorithms_ChakravalaState before;  /**< Triple before. */
  datamunge_algorithms_ChakravalaChoice choice; /**< Multiplier choice. */
  datamunge_algorithms_ChakravalaState after;   /**< Triple after. */
} datamunge_algorithms_ChakravalaStep;

/** @brief Setup, updates and solution. Release with datamunge_algorithms_ChakravalaTrace_free(). */
typedef struct datamunge_algorithms_ChakravalaTrace {
  uint64_t N;                                    /**< Coefficient. */
  datamunge_algorithms_ChakravalaState initial;  /**< Floor-root setup. */
  datamunge_algorithms_ChakravalaStep* steps;    /**< Library-allocated updates (NULL when none). */
  size_t step_count;                             /**< Number of updates. */
  datamunge_algorithms_PellSolution solution;    /**< Solution or square-input sentinel. */
} datamunge_algorithms_ChakravalaTrace;

/** @brief Releases @p trace's updates and zeroes the list (NULL is allowed).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_ChakravalaTrace_free(datamunge_algorithms_ChakravalaTrace* trace);

/** @brief Solves x^2 - N y^2 = 1 with at most 100000 updates.
 *  @param N Coefficient (square N gives the not-found sentinel).
 *  @param out Receives the solution.
 *  @return DATAMUNGE_OK; DATAMUNGE_OVERFLOW when a coordinate or auxiliary value leaves its range;
 *          DATAMUNGE_LENGTH_ERROR when the update budget is exhausted; DATAMUNGE_LOGIC_ERROR on an
 *          internal invariant failure. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_chakravala(uint64_t N, datamunge_algorithms_PellSolution* out);

/** @brief As datamunge_algorithms_chakravala(), recording every update.
 *  @param N Coefficient.
 *  @param max_steps Maximum updates (zero allowed).
 *  @param out Receives the trace; release with datamunge_algorithms_ChakravalaTrace_free().
 *  @return As datamunge_algorithms_chakravala(); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_chakravala_trace(uint64_t N, size_t max_steps,
                                                                       datamunge_algorithms_ChakravalaTrace* out);

/** @brief Whether @p solution is a found pair with x > 1, y > 0 and x^2 - N y^2 = 1 for N >= 2
 *         (checked by coprime factor cancellation of (x - 1)(x + 1) = N y y, without overflow).
 *  @param N Coefficient.
 *  @param solution The candidate.
 *  @return The check result. */
DATAMUNGE_C_API bool datamunge_algorithms_pell_is_solution(uint64_t N,
                                                           const datamunge_algorithms_PellSolution* solution);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CHAKRAVALA_H */
