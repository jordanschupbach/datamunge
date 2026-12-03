/// @file blum_blum_shub_analysis.cpp
/// @brief Actual BBS bit recording and bounded first-repeat analysis from the engine's shared transition.
#include <datamunge/random/blum_blum_shub_analysis.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/random/analysis.h>

#include <algorithm>
#include <limits>
namespace datamunge::random {

std::vector<BlumBlumShubStep> blum_blum_shub_trace(BlumBlumShub& engine, std::size_t count) {
  std::vector<datamunge_random_BlumBlumShubStep> steps(count);
  datamunge_random_blum_blum_shub_trace(engine.native(), count, steps.data());
  std::vector<BlumBlumShubStep> result;
  result.reserve(count);
  for (const auto& s : steps) result.push_back({s.before, s.after, s.bit});
  return result;
}

BlumBlumShubOrbit blum_blum_shub_orbit(const BlumBlumShub& engine, std::size_t max_steps) {
  std::uint64_t* states = nullptr;
  std::size_t count = 0;
  int closed = 0;
  BlumBlumShubOrbit result;
  base::check(datamunge_random_blum_blum_shub_orbit(engine.native(), max_steps, &states, &count, &closed,
                                                     &result.transient, &result.period));
  result.states.assign(states, states + count);
  datamunge_free(states);
  result.closed = closed != 0;
  return result;
}
} // namespace datamunge::random
