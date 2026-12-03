#pragma once

/// \file quantum_sim.hpp
/// \brief A minimal state-vector quantum simulator: qubits, gates, and measurement.
///
/// This is the shared substrate for the quantum-algorithm reports (Deutsch-Jozsa,
/// Bernstein-Vazirani, Grover, Simon, QFT, phase estimation). An \f$n\f$-qubit register is a
/// unit vector of \f$2^n\f$ complex amplitudes; a basis state is indexed by the integer whose
/// bit \f$q\f$ is the value of qubit \f$q\f$ (qubit 0 = least significant bit). Gates are
/// unitary maps applied in place: single-qubit gates (Hadamard, Pauli-X, phase), the
/// two-qubit CNOT and controlled-phase, and helpers to read out measurement probabilities.
/// Everything is exact (no sampling) so the algorithm reports can print deterministic
/// amplitudes and probabilities.

#include <datamunge/algorithms/quantum_sim.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <utility>
#include <vector>

namespace datamunge::algorithms {

/// A complex amplitude.
using Complex      = std::complex<double>;
/// An n-qubit state: 2^n amplitudes, basis index bit q = qubit q.
using QuantumState = std::vector<Complex>;

/// \brief C views of std::complex<double> amplitudes (layout-compatible {re, im} pairs).
namespace quantum_detail {
static_assert(sizeof(Complex) == sizeof(datamunge_algorithms_c128));
/// \brief Mutable C view of the amplitudes.
inline datamunge_algorithms_c128* c(QuantumState& s) noexcept {
    return reinterpret_cast<datamunge_algorithms_c128*>(s.data());
}
/// \brief Read-only C view of the amplitudes.
inline const datamunge_algorithms_c128* c(const QuantumState& s) noexcept {
    return reinterpret_cast<const datamunge_algorithms_c128*>(s.data());
}
/// \brief One C complex value.
inline datamunge_algorithms_c128 c(Complex z) noexcept { return {z.real(), z.imag()}; }
}  // namespace quantum_detail

/// \brief The \f$n\f$-qubit ground state \f$|0\cdots0\rangle\f$.
inline QuantumState qstate_zero(int n) {
    QuantumState s(std::size_t{1} << n);
    datamunge_algorithms_qstate_zero(quantum_detail::c(s), s.size());
    return s;
}

/// \brief Apply an arbitrary single-qubit gate [[m00,m01],[m10,m11]] to qubit \c q.
inline void apply_single(QuantumState& s, int q, Complex m00, Complex m01, Complex m10, Complex m11) {
    using quantum_detail::c;
    datamunge_algorithms_apply_single(c(s), s.size(), q, c(m00), c(m01), c(m10), c(m11));
}

/// \brief Hadamard gate on qubit \c q.
inline void h_gate(QuantumState& s, int q) { datamunge_algorithms_h_gate(quantum_detail::c(s), s.size(), q); }

/// \brief Pauli-X (bit flip) on qubit \c q.
inline void x_gate(QuantumState& s, int q) { datamunge_algorithms_x_gate(quantum_detail::c(s), s.size(), q); }

/// \brief Phase gate: multiply the \f$|1\rangle\f$ component of qubit \c q by \f$e^{i\theta}\f$.
inline void phase_gate(QuantumState& s, int q, double theta) {
    datamunge_algorithms_phase_gate(quantum_detail::c(s), s.size(), q, theta);
}

/// \brief Controlled-NOT: flip \c target when \c control is \f$|1\rangle\f$.
inline void cnot(QuantumState& s, int control, int target) {
    datamunge_algorithms_cnot(quantum_detail::c(s), s.size(), control, target);
}

/// \brief Controlled-phase: multiply by \f$e^{i\theta}\f$ when both qubits are \f$|1\rangle\f$.
inline void controlled_phase(QuantumState& s, int control, int target, double theta) {
    datamunge_algorithms_controlled_phase(quantum_detail::c(s), s.size(), control, target, theta);
}

/// \brief Swap two qubits (used e.g. for the QFT's bit reversal).
inline void swap_qubits(QuantumState& s, int a, int b) {
    datamunge_algorithms_swap_qubits(quantum_detail::c(s), s.size(), a, b);
}

/// \brief Probability of measuring qubit \c q as \f$|1\rangle\f$.
inline double prob_one(const QuantumState& s, int q) {
    return datamunge_algorithms_prob_one(quantum_detail::c(s), s.size(), q);
}

/// \brief Full measurement distribution: \f$|amp_i|^2\f$ over all basis states.
inline std::vector<double> probabilities(const QuantumState& s) {
    std::vector<double> p(s.size());
    datamunge_algorithms_probabilities(quantum_detail::c(s), s.size(), p.data());
    return p;
}

/// \brief Index of the most probable basis state (argmax of \f$|amp_i|^2\f$).
inline std::size_t most_probable(const QuantumState& s) {
    return datamunge_algorithms_most_probable(quantum_detail::c(s), s.size());
}

}  // namespace datamunge::algorithms
