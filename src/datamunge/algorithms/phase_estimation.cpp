/// @file phase_estimation.cpp
/// @brief Counting-register phase estimation (wrapper over datamunge/algorithms/phase_estimation.h).
#include <datamunge/algorithms/phase_estimation.h>
#include <datamunge/algorithms/phase_estimation.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Convert a C result.
PhaseEstimationResult convert(const datamunge_algorithms_PhaseEstimationResult& r) {
  return {r.estimate, r.measured, r.probability};
}
/// @brief Copy C amplitudes into an owned state.
QuantumState state_of(const datamunge_algorithms_c128* s, std::size_t n) {
  QuantumState out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) out.emplace_back(s[i].re, s[i].im);
  return out;
}
/// @brief Releases a C trace.
struct TraceGuard {
  datamunge_algorithms_PhaseEstimationTrace t{};
  ~TraceGuard() { datamunge_algorithms_PhaseEstimationTrace_free(&t); }
};
} // namespace
PhaseEstimationResult phase_estimation(int t, double phi) {
  datamunge_algorithms_PhaseEstimationResult r{};
  base::check(datamunge_algorithms_phase_estimation(t, phi, &r));
  return convert(r);
}
PhaseEstimationTrace phase_estimation_trace(int t, double phi, PhaseEstimationOptions options) {
  const datamunge_algorithms_PhaseEstimationOptions o{options.max_basis_states, options.max_trace_entries};
  TraceGuard g;
  base::check(datamunge_algorithms_phase_estimation_trace(t, phi, &o, &g.t));
  const auto&          c = g.t;
  PhaseEstimationTrace out;
  out.result            = convert(c.result);
  out.qubits            = c.qubits;
  out.phase             = c.phase;
  out.after_hadamards   = state_of(c.after_hadamards, c.size);
  out.after_kickback    = state_of(c.after_kickback, c.size);
  out.after_inverse_qft = state_of(c.after_inverse_qft, c.size);
  out.distribution.assign(c.distribution, c.distribution + c.size);
  out.hadamards   = c.hadamards;
  out.phase_gates = c.phase_gates;
  return out;
}
} // namespace datamunge::algorithms
