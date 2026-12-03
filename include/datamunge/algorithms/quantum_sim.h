/** @file quantum_sim.h
 *  @brief Minimal exact state-vector quantum simulator: gates and measurement probabilities.
 *
 *  An n-qubit state is 2^n complex amplitudes (datamunge_algorithms_c128, from fft.h); basis
 *  index bit q is qubit q (qubit 0 = least significant bit). Qubit indices must be in
 *  [0, 64) and the state size a power of two covering them; nothing is checked (as in C++).
 *  Complex products follow C Annex G (as std::complex<double>).
 *
 *  C++: datamunge/algorithms/quantum_sim.hpp wraps this API (datamunge::algorithms::qstate_zero,
 *  apply_single, h_gate, x_gate, phase_gate, cnot, controlled_phase, swap_qubits, prob_one,
 *  probabilities, most_probable).
 */
#ifndef DATAMUNGE_ALGORITHMS_QUANTUM_SIM_H
#define DATAMUNGE_ALGORITHMS_QUANTUM_SIM_H

#include <datamunge/algorithms/fft.h>
#include <datamunge/base/export.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Sets @p s to the ground state |0...0> (amplitude 1 at index 0).
 *  @param s Amplitudes.
 *  @param size Number of amplitudes (at least 1). */
DATAMUNGE_C_API void datamunge_algorithms_qstate_zero(datamunge_algorithms_c128* s, size_t size);

/** @brief Applies the single-qubit gate [[m00, m01], [m10, m11]] to qubit @p q.
 *  @param s Amplitudes.
 *  @param size Number of amplitudes.
 *  @param q Qubit.
 *  @param m00 Gate entry.
 *  @param m01 Gate entry.
 *  @param m10 Gate entry.
 *  @param m11 Gate entry. */
DATAMUNGE_C_API void datamunge_algorithms_apply_single(datamunge_algorithms_c128* s, size_t size, int q,
                                                       datamunge_algorithms_c128 m00, datamunge_algorithms_c128 m01,
                                                       datamunge_algorithms_c128 m10, datamunge_algorithms_c128 m11);

/** @brief Hadamard gate on qubit @p q.
 *  @param s Amplitudes.
 *  @param size Number of amplitudes.
 *  @param q Qubit. */
DATAMUNGE_C_API void datamunge_algorithms_h_gate(datamunge_algorithms_c128* s, size_t size, int q);

/** @brief Pauli-X (bit flip) on qubit @p q.
 *  @param s Amplitudes.
 *  @param size Number of amplitudes.
 *  @param q Qubit. */
DATAMUNGE_C_API void datamunge_algorithms_x_gate(datamunge_algorithms_c128* s, size_t size, int q);

/** @brief Multiplies the |1> component of qubit @p q by e^{i theta}.
 *  @param s Amplitudes.
 *  @param size Number of amplitudes.
 *  @param q Qubit.
 *  @param theta Phase. */
DATAMUNGE_C_API void datamunge_algorithms_phase_gate(datamunge_algorithms_c128* s, size_t size, int q, double theta);

/** @brief Controlled-NOT: flips @p target when @p control is |1>.
 *  @param s Amplitudes.
 *  @param size Number of amplitudes.
 *  @param control Control qubit.
 *  @param target Target qubit. */
DATAMUNGE_C_API void datamunge_algorithms_cnot(datamunge_algorithms_c128* s, size_t size, int control, int target);

/** @brief Controlled phase: multiplies by e^{i theta} when both qubits are |1>.
 *  @param s Amplitudes.
 *  @param size Number of amplitudes.
 *  @param control Control qubit.
 *  @param target Target qubit.
 *  @param theta Phase. */
DATAMUNGE_C_API void datamunge_algorithms_controlled_phase(datamunge_algorithms_c128* s, size_t size, int control,
                                                           int target, double theta);

/** @brief Swaps two qubits (three CNOTs; nothing when a == b).
 *  @param s Amplitudes.
 *  @param size Number of amplitudes.
 *  @param a Qubit.
 *  @param b Qubit. */
DATAMUNGE_C_API void datamunge_algorithms_swap_qubits(datamunge_algorithms_c128* s, size_t size, int a, int b);

/** @brief Probability of measuring qubit @p q as |1>.
 *  @param s Amplitudes.
 *  @param size Number of amplitudes.
 *  @param q Qubit.
 *  @return Sum of |amp|^2 over basis states with bit q set. */
DATAMUNGE_C_API double datamunge_algorithms_prob_one(const datamunge_algorithms_c128* s, size_t size, int q);

/** @brief Writes |amp_i|^2 for every basis state.
 *  @param s Amplitudes.
 *  @param size Number of amplitudes.
 *  @param out Caller buffer of @p size entries. */
DATAMUNGE_C_API void datamunge_algorithms_probabilities(const datamunge_algorithms_c128* s, size_t size, double* out);

/** @brief Index of the first most probable basis state.
 *  @param s Amplitudes.
 *  @param size Number of amplitudes.
 *  @return The argmax of |amp_i|^2 (0 for an empty state). */
DATAMUNGE_C_API size_t datamunge_algorithms_most_probable(const datamunge_algorithms_c128* s, size_t size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_QUANTUM_SIM_H */
