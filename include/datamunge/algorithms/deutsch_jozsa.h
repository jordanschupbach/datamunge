/** @file deutsch_jozsa.h
 *  @brief Deutsch-Jozsa constant/balanced decision on the state-vector simulator, with a
 *         recorded variant and the sequential classical comparison.
 *
 *  C++: datamunge/algorithms/deutsch_jozsa.hpp wraps this API (deutsch_jozsa,
 *  deutsch_jozsa_trace, deutsch_jozsa_classical).
 *
 *  Reference: D. Deutsch and R. Jozsa (1992), Rapid solution of problems by quantum computation,
 *  Proc. R. Soc. Lond. A 439, 553-558.
 */
#ifndef DATAMUNGE_ALGORITHMS_DEUTSCH_JOZSA_H
#define DATAMUNGE_ALGORITHMS_DEUTSCH_JOZSA_H

#include <datamunge/algorithms/fft.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Oracle f(x): writes f(x) to @p out (its low bit is used); a failure status stops the run.
 *  @param user Caller data.  @param x Basis input.  @param out Receives f(x). */
typedef datamunge_status (*datamunge_algorithms_DeutschJozsaOracle)(void* user, size_t x, int* out);

/** @brief Numerical decision. */
typedef struct datamunge_algorithms_DeutschJozsaResult {
  bool constant;        /**< prob_all_zero > 0.5. */
  double prob_all_zero; /**< Squared final all-zero amplitude. */
} datamunge_algorithms_DeutschJozsaResult;

/** @brief Exact truth-table category (values match C++ DeutschJozsaPromise). */
typedef enum datamunge_algorithms_DeutschJozsaPromise {
  DATAMUNGE_ALGORITHMS_DEUTSCH_JOZSA_CONSTANT = 0, /**< All outputs equal. */
  DATAMUNGE_ALGORITHMS_DEUTSCH_JOZSA_BALANCED = 1, /**< Exactly half are one. */
  DATAMUNGE_ALGORITHMS_DEUTSCH_JOZSA_NEITHER = 2   /**< Neither. */
} datamunge_algorithms_DeutschJozsaPromise;

/** @brief Logical and classical work. */
typedef struct datamunge_algorithms_DeutschJozsaWork {
  size_t oracle_applications; /**< Whole-register phase applications. */
  size_t callback_calls;      /**< Oracle evaluations. */
  size_t hadamard_gates;      /**< Single-qubit Hadamards. */
  size_t butterflies;         /**< Amplitude-pair updates. */
  size_t phase_flips;         /**< Amplitude sign flips. */
} datamunge_algorithms_DeutschJozsaWork;

/** @brief Recorded run. Release with datamunge_algorithms_DeutschJozsaTrace_free(). */
typedef struct datamunge_algorithms_DeutschJozsaTrace {
  datamunge_algorithms_DeutschJozsaResult result;   /**< Decision. */
  int n;                                            /**< Qubits. */
  size_t size;                                      /**< 2^n: length of each array below. */
  int* truth_table;                                 /**< f(x) & 1 in ascending x (library-allocated). */
  datamunge_algorithms_c128* before_oracle;         /**< State after the first Hadamards. */
  datamunge_algorithms_c128* after_oracle;          /**< Phase-marked state. */
  datamunge_algorithms_c128* final_state;           /**< State after the final Hadamards. */
  size_t ones;                                      /**< Number of ones. */
  double mean_phase;                                /**< 1 - 2 ones / size. */
  datamunge_algorithms_DeutschJozsaPromise promise; /**< Category. */
  datamunge_algorithms_DeutschJozsaWork work;       /**< Work. */
} datamunge_algorithms_DeutschJozsaTrace;

/** @brief Sequential classical decision under the promise. */
typedef struct datamunge_algorithms_DeutschJozsaClassicalResult {
  bool constant;  /**< Decision. */
  size_t queries; /**< Evaluations made. */
} datamunge_algorithms_DeutschJozsaClassicalResult;

/** @brief Releases the arrays of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_DeutschJozsaTrace_free(datamunge_algorithms_DeutschJozsaTrace* trace);

/** @brief Deutsch-Jozsa on n qubits.
 *  @param n Qubits in [0, 64).  @param f Oracle (non-NULL).  @param user Oracle data.
 *  @param out Receives the decision.
 *  @return DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY; an oracle status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_deutsch_jozsa(int n, datamunge_algorithms_DeutschJozsaOracle f,
                                                                    void* user,
                                                                    datamunge_algorithms_DeutschJozsaResult* out);

/** @brief Deutsch-Jozsa with states, table and work recorded.
 *  @param n Qubits.  @param f Oracle.  @param user Oracle data.
 *  @param max_basis_states Cap on 2^n; zero disables (C++ default 1048576).
 *  @param out Receives the trace (release with datamunge_algorithms_DeutschJozsaTrace_free()).
 *  @return As datamunge_algorithms_deutsch_jozsa(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_deutsch_jozsa_trace(int n,
                                                                          datamunge_algorithms_DeutschJozsaOracle f,
                                                                          void* user, size_t max_basis_states,
                                                                          datamunge_algorithms_DeutschJozsaTrace* out);

/** @brief Classical sequential test: stops at the first differing output or after 2^(n-1) + 1 queries.
 *  @param n Qubits.  @param f Oracle.  @param user Oracle data.  @param out Receives the decision.
 *  @return DATAMUNGE_INVALID_ARGUMENT; an oracle status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_deutsch_jozsa_classical(
    int n, datamunge_algorithms_DeutschJozsaOracle f, void* user,
    datamunge_algorithms_DeutschJozsaClassicalResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DEUTSCH_JOZSA_H */
