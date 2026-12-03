/// @file sfc64_analysis.cpp
/// @brief Single actual raw stream and bit/byte counter producer.
#include <datamunge/random/sfc64_analysis.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/random/analysis.h>

#include <algorithm>
#include <limits>
/// @brief Canonical checked native producers and owned algorithm values.
namespace datamunge::random {

namespace {

Sfc64Run sample(std::uint64_t seed, std::size_t count, const Sfc64Options& o, bool capture) {
  base::check(datamunge_random_sfc64_sample(seed, count, o.max_draws, o.max_trace_entries, capture, nullptr,
                                            nullptr, nullptr));
  Sfc64Run out;
  out.outputs.resize(count);
  std::vector<datamunge_random_Sfc64Step> steps(capture ? count : 0);
  datamunge_random_Sfc64Summary summary{};
  base::check(datamunge_random_sfc64_sample(seed, count, o.max_draws, o.max_trace_entries, capture, out.outputs.data(),
                                            capture ? steps.data() : nullptr, &summary));
  std::copy(std::begin(summary.ones), std::end(summary.ones), out.ones.begin());
  std::copy(std::begin(summary.low_bytes), std::end(summary.low_bytes), out.low_bytes.begin());
  std::copy(std::begin(summary.initial), std::end(summary.initial), out.initial.begin());
  std::copy(std::begin(summary.final), std::end(summary.final), out.final.begin());
  out.steps.reserve(steps.size());
  for (const auto& s : steps) {
    Sfc64Step step;
    std::copy(std::begin(s.before), std::end(s.before), step.before.begin());
    step.value = s.value;
    std::copy(std::begin(s.after), std::end(s.after), step.after.begin());
    out.steps.push_back(step);
  }
  return out;
}

} // namespace

Sfc64Run sfc64_run(std::uint64_t seed, std::size_t n, const Sfc64Options& o) { return sample(seed, n, o, false); }

Sfc64Run sfc64_trace(std::uint64_t seed, std::size_t n, const Sfc64Options& o) { return sample(seed, n, o, true); }
} // namespace datamunge::random
