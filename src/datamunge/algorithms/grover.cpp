/// @file grover.cpp
/// @brief C++ wrappers over the C Grover API (grover.h).
#include <datamunge/algorithms/grover.h>
#include <datamunge/algorithms/grover.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief C caps from the C++ record.
datamunge_algorithms_GroverOptions to_c(const GroverOptions& o) { return {o.max_amplitudes, o.max_trace_entries}; }
/// @brief Owned C++ state from a C amplitude array.
QuantumState state(const datamunge_algorithms_c128* s, std::size_t n) {
  QuantumState out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = {s[i].re, s[i].im};
  return out;
}
/// @brief C++ run from the C record.
GroverRun from_c(const datamunge_algorithms_GroverRun& c) {
  GroverRun r;
  r.result = {c.result.measured, c.result.success_prob, c.result.iterations};
  r.state  = state(c.state, c.size);
  const auto& w = c.work;
  r.work = {w.initialized_slots, w.hadamard_gates, w.hadamard_pairs, w.oracle_calls,
            w.mean_terms,        w.diffusion_updates, w.argmax_terms};
  return r;
}
} // namespace
namespace detail {
void grover_step(QuantumState& s, std::size_t target) {
  base::check(datamunge_algorithms_grover_step(quantum_detail::c(s), s.size(), target));
}
} // namespace detail
GroverResult grover(int n, std::size_t target) {
  datamunge_algorithms_GroverResult r;
  base::check(datamunge_algorithms_grover(n, target, &r));
  return {r.measured, r.success_prob, r.iterations};
}
GroverRun grover_run(int n, std::size_t target, int iterations, GroverOptions options) {
  datamunge_algorithms_GroverRun c{};
  base::check(datamunge_algorithms_grover_run(n, target, iterations, to_c(options), &c));
  struct Release {
    datamunge_algorithms_GroverRun* c;
    ~Release() { datamunge_algorithms_GroverRun_free(c); }
  } release{&c};
  return from_c(c);
}
GroverTrace grover_trace(int n, std::size_t target, int iterations, GroverOptions options) {
  datamunge_algorithms_GroverTrace c{};
  base::check(datamunge_algorithms_grover_trace(n, target, iterations, to_c(options), &c));
  struct Release {
    datamunge_algorithms_GroverTrace* c;
    ~Release() { datamunge_algorithms_GroverTrace_free(c); }
  } release{&c};
  GroverTrace t;
  t.run     = from_c(c.run);
  t.initial = state(c.initial, c.run.size);
  t.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    GroverStep step;
    step.iteration          = s.iteration;
    step.after_oracle       = state(s.after_oracle, c.run.size);
    step.oracle_mean        = {s.oracle_mean.re, s.oracle_mean.im};
    step.after_diffusion    = state(s.after_diffusion, c.run.size);
    step.marked_probability = s.marked_probability;
    t.steps.push_back(std::move(step));
  }
  t.captured_entries = c.captured_entries;
  return t;
}
std::vector<double> grover_success_trace(int n, std::size_t target, int max_iters) {
  double* p         = nullptr;
  std::size_t count = 0;
  base::check(datamunge_algorithms_grover_success_trace(n, target, max_iters, &p, &count));
  base::CBuffer<double> owned(p);
  return std::vector<double>(p, p + count);
}
int grover_first_peak_iterations(int n) {
  int out;
  base::check(datamunge_algorithms_grover_first_peak_iterations(n, &out));
  return out;
}
} // namespace datamunge::algorithms
