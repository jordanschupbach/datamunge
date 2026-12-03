/** @file phase_estimation.h
 *  @brief Deterministic counting-register phase estimation on the state-vector simulator, with
 *         optional stage snapshots.
 *
 *  Prepares t Hadamards, applies phase 2 pi phi 2^q to each bit q, runs the inverse QFT and
 *  reports the first strict maximum of the final probabilities (no sampling).
 *
 *  C++: datamunge/algorithms/phase_estimation.hpp wraps this API (phase_estimation,
 *  phase_estimation_trace).
 *
 *  Reference: A. Kitaev (1995), https://arxiv.org/abs/quant-ph/9511026 .
 */
#ifndef DATAMUNGE_ALGORITHMS_PHASE_ESTIMATION_H
#define DATAMUNGE_ALGORITHMS_PHASE_ESTIMATION_H

#include <datamunge/algorithms/fft.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Modal outcome of the counting register. */
typedef struct datamunge_algorithms_PhaseEstimationResult {
  double estimate;    /**< measured / 2^t. */
  size_t measured;    /**< First index of maximal probability. */
  double probability; /**< Its squared magnitude. */
} datamunge_algorithms_PhaseEstimationResult;

/** @brief Limits; zero disables (C++ defaults 1048576 each). */
typedef struct datamunge_algorithms_PhaseEstimationOptions {
  size_t max_basis_states;  /**< Allowed 2^t amplitudes. */
  size_t max_trace_entries; /**< Allowed 4 * 2^t retained entries (trace only). */
} datamunge_algorithms_PhaseEstimationOptions;

/** @brief Stage snapshots of one run; release with datamunge_algorithms_PhaseEstimationTrace_free(). */
typedef struct datamunge_algorithms_PhaseEstimationTrace {
  datamunge_algorithms_PhaseEstimationResult result; /**< Modal result. */
  int qubits;                                         /**< t. */
  double phase;                                       /**< phi. */
  size_t size;                                        /**< 2^t, the length of every array below. */
  datamunge_algorithms_c128* after_hadamards;         /**< State after the t Hadamards. */
  datamunge_algorithms_c128* after_kickback;          /**< State after the t phase gates. */
  datamunge_algorithms_c128* after_inverse_qft;       /**< State after the inverse QFT. */
  double* distribution;                               /**< Final squared magnitudes. */
  size_t hadamards;                                   /**< Preparation Hadamard calls. */
  size_t phase_gates;                                 /**< Phase-kickback gate calls. */
} datamunge_algorithms_PhaseEstimationTrace;

/** @brief The C++ default options. @return {1048576, 1048576}. */
DATAMUNGE_C_API datamunge_algorithms_PhaseEstimationOptions datamunge_algorithms_PhaseEstimationOptions_default(void);

/** @brief Releases a trace's arrays and zeroes it (NULL is ignored). @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_PhaseEstimationTrace_free(datamunge_algorithms_PhaseEstimationTrace* trace);

/** @brief Simulates t counting qubits with default options and returns the modal estimate.
 *  @param t Qubits, 0 <= t < bits of size_t.  @param phi Finite phase in [0, 1).
 *  @param out Receives the result.
 *  @return DATAMUNGE_INVALID_ARGUMENT "phase estimation qubits/phase"; DATAMUNGE_LENGTH_ERROR
 *          "phase estimation basis policy"; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_phase_estimation(int t, double phi,
                                                                       datamunge_algorithms_PhaseEstimationResult* out);

/** @brief The same simulation, keeping the stage states.
 *  @param t Qubits.  @param phi Phase in [0, 1).  @param options Limits (NULL = defaults).
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_phase_estimation(), plus DATAMUNGE_LENGTH_ERROR
 *          "phase estimation history policy". */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_phase_estimation_trace(
    int t, double phi, const datamunge_algorithms_PhaseEstimationOptions* options,
    datamunge_algorithms_PhaseEstimationTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_PHASE_ESTIMATION_H */
