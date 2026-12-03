/// @file lagged_fibonacci_analysis.cpp
/// @brief Complete preallocated actual consuming ring capture and copied-engine parity orbit.
#include <datamunge/random/lagged_fibonacci_analysis.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/random/analysis.h>

#include <algorithm>
#include <limits>
namespace datamunge::random {

LaggedFibonacciTrace lagged_fibonacci_trace(LaggedFibonacci64& generator, std::size_t count,
                                            std::size_t max_entries) {
  const std::size_t k = generator.long_lag();
  std::size_t captured = 0;
  // Validate (count 0 records nothing) before allocating the step records.
  base::check(datamunge_random_lagged_fibonacci_trace(generator.state_.data(), k, generator.short_lag_,
                                                       &generator.index_, 0, 0, nullptr, &captured));
  if (count > std::numeric_limits<std::size_t>::max() - 2 * k)
    base::check(datamunge_error(DATAMUNGE_LENGTH_ERROR, "LFG capture count overflow"));
  if (max_entries && 2 * k + count > max_entries)
    base::check(datamunge_error(DATAMUNGE_LENGTH_ERROR, "LFG capture quota"));
  if (count > std::vector<LaggedFibonacciStep>().max_size())
    base::check(datamunge_error(DATAMUNGE_LENGTH_ERROR, "LFG record geometry"));
  LaggedFibonacciTrace out;
  out.short_lag     = generator.short_lag();
  out.long_lag      = k;
  out.initial_index = generator.ring_index();
  out.initial_state = generator.state_words();
  std::vector<datamunge_random_LaggedFibonacciStep> steps(count);
  base::check(datamunge_random_lagged_fibonacci_trace(generator.state_.data(), k, generator.short_lag_,
                                                       &generator.index_, count, max_entries, steps.data(),
                                                       &out.captured_entries));
  out.steps.reserve(count);
  for (const auto& s : steps)
    out.steps.push_back({s.write_index, s.short_index, s.long_word, s.short_word, s.value, s.next_index});
  out.final_state = generator.state_words();
  out.final_index = generator.ring_index();
  return out;
}

LaggedFibonacciParityOrbit lagged_fibonacci_parity_orbit(const LaggedFibonacci64& generator,
                                                         std::size_t max_states) {
  LaggedFibonacciParityOrbit out;
  std::uint64_t* masks = nullptr;
  std::size_t count = 0;
  int complete = 0;
  base::check(datamunge_random_lagged_fibonacci_parity_orbit(
      generator.state_words().data(), generator.long_lag(), generator.short_lag(), generator.ring_index(),
      max_states, &masks, &count, &complete, &out.repeat_offset, &out.period));
  out.short_lag = generator.short_lag();
  out.long_lag  = generator.long_lag();
  out.masks.assign(masks, masks + count);
  datamunge_free(masks);
  out.complete = complete != 0;
  return out;
}
} // namespace datamunge::random
