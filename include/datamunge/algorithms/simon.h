/** @file simon.h
 *  @brief Exact state-vector simulation of Simon's algorithm with support enumeration and binary
 *         elimination of the nonzero support rows.
 *
 *  The 2n-qubit state is prepared with Hadamards on the input register, the known two-to-one
 *  oracle f(x) = min(x, x XOR s) is written into the output register, and Hadamards are applied
 *  again. All input strings y with marginal probability above 1e-9 (y != 0) are enumerated, and
 *  Gauss-Jordan elimination over GF(2) recovers s from their nullspace.
 *
 *  C++: datamunge/algorithms/simon.hpp (simon, simon_run, simon_trace) wraps this API.
 *
 *  Reference: Simon (1997), On the power of quantum computation, SIAM J. Comput. 26(5),
 *  1474-1483, doi:10.1137/S0097539796298637.
 */
#ifndef DATAMUNGE_ALGORITHMS_SIMON_H
#define DATAMUNGE_ALGORITHMS_SIMON_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Limits (zero disables a limit). */
typedef struct datamunge_algorithms_SimonOptions {
  size_t max_amplitudes;     /**< 2^(2n) amplitude count (default 1048576). */
  size_t max_history_values; /**< Reduction records plus copied rows (default 1000000). */
} datamunge_algorithms_SimonOptions;

/** @brief One elimination pivot; its rows are rows[0..row_count) of the run's pool at row_begin. */
typedef struct datamunge_algorithms_SimonReduction {
  int column;       /**< Pivot column (bit). */
  size_t pivot_row; /**< Destination pivot row. */
  size_t row_begin; /**< First row in the run's reduction_rows pool. */
  size_t row_count; /**< Row matrix size after this pivot. */
} datamunge_algorithms_SimonReduction;

/** @brief Result, counters and optional elimination history.
 *  Release with datamunge_algorithms_SimonRun_free(). */
typedef struct datamunge_algorithms_SimonRun {
  size_t recovered_period;   /**< Nullspace direction recovered from the support rows. */
  size_t* observed_y;        /**< Nonzero support strings, ascending. */
  size_t observed_count;     /**< Number of support strings. */
  double* probabilities;     /**< Input-register marginal (2^n values, including y = 0). */
  size_t probability_count;  /**< 2^n. */
  size_t amplitudes;         /**< 2^(2n). */
  size_t hadamard_calls;     /**< 2n. */
  size_t oracle_writes;      /**< 2^n. */
  size_t row_xors;           /**< Elimination row XORs. */
  int rank;                  /**< Rank of the support rows. */
  datamunge_algorithms_SimonReduction* reduction; /**< Elimination states (capture only). */
  size_t reduction_count;    /**< Number of states. */
  size_t* reduction_rows;    /**< Pooled row matrices of all states. */
  size_t reduction_row_count; /**< Pool size. */
} datamunge_algorithms_SimonRun;

/** @brief The C++ default options. */
DATAMUNGE_C_API datamunge_algorithms_SimonOptions datamunge_algorithms_SimonOptions_default(void);
/** @brief Releases a run and zeroes it (NULL is ignored). @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_SimonRun_free(datamunge_algorithms_SimonRun* run);

/** @brief Simulates Simon's algorithm for width n and hidden period s.
 *  @param n Input width in [1, 15].  @param period Nonzero s below 2^n.
 *  @param options Limits (NULL = defaults).  @param capture Whether to record elimination states.
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("simon: bit width", "simon: nonzero in-range
 *          period"); DATAMUNGE_LENGTH_ERROR ("simon: amplitudes", "simon: history capacity",
 *          "simon: history"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_simon_run(int n, size_t period,
                                                                const datamunge_algorithms_SimonOptions* options,
                                                                bool capture, datamunge_algorithms_SimonRun* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SIMON_H */
