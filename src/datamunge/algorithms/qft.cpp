/// @file qft.cpp
/// @brief C++ wrappers over the C QFT gate network (qft.h).
#include <datamunge/algorithms/qft.h>
#include <datamunge/algorithms/qft.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Copies C amplitudes into a state.
QuantumState state_of(const datamunge_algorithms_c128* p, std::size_t n) {
  QuantumState s;
  s.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    s.emplace_back(p[i].re, p[i].im);
  return s;
}
/// @brief Runs the C network and converts its output.
QFTTrace produce(const QuantumState& s, int n, bool inverse, QFTOptions options, bool capture) {
  const datamunge_algorithms_QFTOptions co{options.max_basis_states, options.max_trace_entries};
  datamunge_algorithms_QFTTrace         c{};
  base::check(datamunge_algorithms_qft_run(quantum_detail::c(s), s.size(), n, inverse, &co, capture, &c));
  base::Handle<datamunge_algorithms_QFTTrace, datamunge_algorithms_QFTTrace_free> owned(&c);
  QFTTrace out;
  out.run.state       = state_of(c.state, c.size);
  out.run.hadamards   = c.hadamards;
  out.run.phase_gates = c.phase_gates;
  out.run.swaps       = c.swaps;
  if (c.initial)
    out.initial = state_of(c.initial, c.size);
  out.gates.reserve(c.gate_count);
  for (std::size_t i = 0; i < c.gate_count; ++i) {
    const auto& g = c.gates[i];
    out.gates.push_back({static_cast<FourierGateKind>(g.kind), g.control, g.target, g.angle,
                         state_of(c.gate_states + g.after_begin, c.size)});
  }
  return out;
}
} // namespace
void qft(QuantumState& s, int n) {
  s = produce(s, n, false, {}, false).run.state;
}
void inverse_qft(QuantumState& s, int n) {
  s = produce(s, n, true, {}, false).run.state;
}
QFTRun qft_run(const QuantumState& s, int n, bool inverse, QFTOptions options) {
  return produce(s, n, inverse, options, false).run;
}
QFTTrace qft_trace(const QuantumState& s, int n, bool inverse, QFTOptions options) {
  return produce(s, n, inverse, options, true);
}
QuantumState qft_comb(int n, std::size_t period, std::size_t offset, QFTOptions options) {
  const datamunge_algorithms_QFTOptions co{options.max_basis_states, options.max_trace_entries};
  datamunge_algorithms_c128*            p    = nullptr;
  std::size_t                           size = 0;
  base::check(datamunge_algorithms_qft_comb(n, period, offset, &co, &p, &size));
  base::CBuffer<datamunge_algorithms_c128> owned(p);
  return state_of(p, size);
}
} // namespace datamunge::algorithms
