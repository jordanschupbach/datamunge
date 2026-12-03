/** @file qft.h
 *  @brief Quantum Fourier transform on an exact state vector, as the standard network of
 *         Hadamards, controlled phases and final bit-reversal swaps, with gate counts and an
 *         optional post-gate state history.
 *
 *  Forward: for j = n-1 down to 0, H(j) then CPHASE(k, j, pi / 2^(j-k)) for k = j-1 down to 0;
 *  then swaps (i, n-1-i). Inverse: the swaps, then for j = 0..n-1 the phases -pi / 2^(j-k)
 *  (k = 0..j-1) followed by H(j). Gates are the quantum_sim.h kernels.
 *
 *  C++: datamunge/algorithms/qft.hpp (qft, inverse_qft, qft_run, qft_trace, qft_comb) wraps
 *  this API.
 *
 *  Reference: Coppersmith (1994), An approximate Fourier transform useful in quantum factoring,
 *  IBM Research Report RC19642; Nielsen and Chuang (2010), Section 5.1.
 */
#ifndef DATAMUNGE_ALGORITHMS_QFT_H
#define DATAMUNGE_ALGORITHMS_QFT_H

#include <datamunge/algorithms/fft.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Gate kind (values match FourierGateKind). */
typedef enum datamunge_algorithms_FourierGateKind {
  DATAMUNGE_ALGORITHMS_FOURIER_HADAMARD = 0,         /**< Single-qubit Hadamard. */
  DATAMUNGE_ALGORITHMS_FOURIER_CONTROLLED_PHASE = 1, /**< Controlled phase. */
  DATAMUNGE_ALGORITHMS_FOURIER_SWAP = 2              /**< Qubit swap. */
} datamunge_algorithms_FourierGateKind;

/** @brief Limits (zero disables a limit). */
typedef struct datamunge_algorithms_QFTOptions {
  size_t max_basis_states;  /**< 2^n amplitudes (default 1048576). */
  size_t max_trace_entries; /**< Initial/final amplitudes plus N + 1 per captured gate (default 1000000). */
} datamunge_algorithms_QFTOptions;

/** @brief One executed gate; its post-gate state is gate_states[after_begin .. after_begin + N). */
typedef struct datamunge_algorithms_FourierGate {
  datamunge_algorithms_FourierGateKind kind; /**< Kind. */
  int control;                               /**< Control bit, first swap bit, or the Hadamard target. */
  int target;                                /**< Transformed bit or second swap bit. */
  double angle;                              /**< Phase angle (zero for other gates). */
  size_t after_begin;                        /**< Offset into the run's gate_states. */
} datamunge_algorithms_FourierGate;

/** @brief Transformed state, gate counts and optional history.
 *  Release with datamunge_algorithms_QFTTrace_free(). */
typedef struct datamunge_algorithms_QFTTrace {
  datamunge_algorithms_c128* state;   /**< Transformed amplitudes (size values). */
  size_t size;                        /**< N = 2^n. */
  size_t hadamards;                   /**< Hadamard calls. */
  size_t phase_gates;                 /**< Controlled-phase calls. */
  size_t swaps;                       /**< Swap calls. */
  datamunge_algorithms_c128* initial; /**< Copy of the input (capture only). */
  datamunge_algorithms_FourierGate* gates; /**< Gates in execution order (capture only). */
  size_t gate_count;                  /**< Number of gates. */
  datamunge_algorithms_c128* gate_states; /**< gate_count x N post-gate amplitudes. */
} datamunge_algorithms_QFTTrace;

/** @brief The C++ default options. */
DATAMUNGE_C_API datamunge_algorithms_QFTOptions datamunge_algorithms_QFTOptions_default(void);
/** @brief Releases a trace and zeroes it (NULL is ignored). @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_QFTTrace_free(datamunge_algorithms_QFTTrace* t);

/** @brief Applies the (inverse) QFT network to a copy of @p s.
 *  @param s Input amplitudes.  @param size Their number (must be 2^n).
 *  @param n Qubit count, 0 <= n < bits of size_t.  @param inverse Whether to run the inverse.
 *  @param options Limits (NULL = defaults).  @param capture Whether to record every gate.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Fourier qubit count", "Fourier state
 *          shape", "Fourier input finite"); DATAMUNGE_LENGTH_ERROR ("Fourier basis cap",
 *          "Fourier history size", "Fourier history cap"); DATAMUNGE_OVERFLOW ("Fourier
 *          nonfinite amplitude"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_qft_run(const datamunge_algorithms_c128* s, size_t size, int n,
                                                              bool inverse,
                                                              const datamunge_algorithms_QFTOptions* options,
                                                              bool capture, datamunge_algorithms_QFTTrace* out);

/** @brief Uniform comb state over offset, offset + period, ... below 2^n.
 *  @param n Qubit count.  @param period Positive spacing.  @param offset First index below 2^n.
 *  @param options Limits (NULL = defaults; only max_basis_states is used).
 *  @param out Receives 2^n amplitudes; release with datamunge_free().
 *  @param size Receives 2^n.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Fourier comb qubits", "Fourier comb
 *          support"); DATAMUNGE_LENGTH_ERROR ("Fourier comb basis cap"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_qft_comb(int n, size_t period, size_t offset,
                                                               const datamunge_algorithms_QFTOptions* options,
                                                               datamunge_algorithms_c128** out, size_t* size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_QFT_H */
