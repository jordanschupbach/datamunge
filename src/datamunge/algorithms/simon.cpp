/// @file simon.cpp
/// @brief C++ wrappers over the C Simon simulation (simon.h).
#include <datamunge/algorithms/simon.h>
#include <datamunge/algorithms/simon.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical checked native producers and owned algorithm values.
namespace datamunge::algorithms {
namespace {
/// @brief Runs the C simulation and converts it.
SimonRun run(int n, std::size_t period, const SimonOptions& o, bool capture) {
  const datamunge_algorithms_SimonOptions co{o.max_amplitudes, o.max_history_values};
  datamunge_algorithms_SimonRun           c{};
  base::check(datamunge_algorithms_simon_run(n, period, &co, capture, &c));
  base::Handle<datamunge_algorithms_SimonRun, datamunge_algorithms_SimonRun_free> owned(&c);
  SimonRun r;
  r.result.recovered_period = c.recovered_period;
  if (c.observed_count)
    r.result.observed_y.assign(c.observed_y, c.observed_y + c.observed_count);
  r.probabilities.assign(c.probabilities, c.probabilities + c.probability_count);
  r.amplitudes     = c.amplitudes;
  r.hadamard_calls = c.hadamard_calls;
  r.oracle_writes  = c.oracle_writes;
  r.row_xors       = c.row_xors;
  r.rank           = c.rank;
  r.reduction.reserve(c.reduction_count);
  for (std::size_t i = 0; i < c.reduction_count; ++i) {
    const auto& s = c.reduction[i];
    r.reduction.push_back(
        {s.column,
         s.pivot_row,
         std::vector<std::size_t>(c.reduction_rows + s.row_begin, c.reduction_rows + s.row_begin + s.row_count)});
  }
  return r;
}
} // namespace
SimonRun simon_run(int n, std::size_t p, const SimonOptions& o) {
  return run(n, p, o, false);
}
SimonRun simon_trace(int n, std::size_t p, const SimonOptions& o) {
  return run(n, p, o, true);
}
SimonResult simon(int n, std::size_t p) {
  return simon_run(n, p).result;
}
} // namespace datamunge::algorithms
