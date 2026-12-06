/// @file exchange_sorts.cpp
/// @brief C++ adapters that own the flip sequence and optional pancake sort history.
#include <datamunge/algorithms/exchange_sorts.h>
#include <datamunge/algorithms/exchange_sorts.hpp>
#include <datamunge/base/bridge.hpp>

#include <stdexcept>
#include <utility>

namespace datamunge::algorithms {
namespace {

/// @brief C++ containers that receive reversal events from the C sort.
struct FlipOutput {
  std::vector<std::size_t>& flips;        ///< Actual reversal lengths.
  std::vector<std::vector<int>>* states; ///< Optional initial and post-reversal snapshots.
};

/// @brief Append the observed prefix length and, when requested, the post-reversal state.
datamunge_status record_flip(void* userdata, std::size_t prefix, const int* values, std::size_t count) noexcept {
  return base::guard([&] {
    auto& output = *static_cast<FlipOutput*>(userdata);
    output.flips.push_back(prefix);
    if (output.states) output.states->emplace_back(values, values + count);
  });
}

/// @brief Traced reversal output and the snapshots of completed greedy steps.
struct TraceOutput {
  FlipOutput flip;                 ///< Reversal observer's C++ output.
  std::vector<PancakeStep>& steps; ///< Completed maximum searches.
};

/// @brief Forward a traced reversal to the shared reversal adapter.
datamunge_status record_trace_flip(void* userdata, std::size_t prefix, const int* values, std::size_t count) noexcept {
  return record_flip(&static_cast<TraceOutput*>(userdata)->flip, prefix, values, count);
}

/// @brief Append the greedy decision and its post-step array.
datamunge_status record_step(void* userdata, std::size_t prefix, std::size_t maximum,
                             std::size_t flip_begin, std::size_t flip_end, const int* values,
                             std::size_t count) noexcept {
  return base::guard([&] {
    auto& history = static_cast<TraceOutput*>(userdata)->steps;
    history.push_back({prefix, maximum, prefix - 1, flip_begin, flip_end, {values, values + count}});
  });
}

} // namespace

PancakeResult pancake_sort(std::vector<int> a) {
  PancakeResult result;
  FlipOutput output{result.flips, nullptr};
  base::check(datamunge_algorithms_pancake_sort(a.data(), a.size(), record_flip, &output));
  result.sorted = std::move(a);
  return result;
}

PancakeTrace pancake_sort_trace(std::vector<int> a, std::size_t cap) {
  if (cap && a.size() > cap) throw std::length_error("pancake history cap");
  PancakeTrace trace;
  trace.states.push_back(a);
  TraceOutput output{{trace.result.flips, &trace.states}, trace.steps};
  base::check(datamunge_algorithms_pancake_sort_trace(a.data(), a.size(), cap, record_trace_flip, record_step,
                                                     &output));
  trace.result.sorted = std::move(a);
  return trace;
}

} // namespace datamunge::algorithms
