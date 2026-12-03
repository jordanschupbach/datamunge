/// @file linear_congruential_analysis.cpp
/// @brief Actual raw affine-step kernel, preadmitted consuming trace, logarithmic jump and bounded low-bit recurrence.
#include <datamunge/random/linear_congruential_analysis.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/random/analysis.h>

#include <algorithm>
#include <limits>
namespace datamunge::random {

namespace {

LCG64Step from_c(const datamunge_random_LCG64Step& step) {
  LCG64Step out;
  out.before                 = step.before;
  out.multiplier             = step.multiplier;
  out.increment              = step.increment;
  out.product                = step.product;
  out.after                  = step.after;
  out.multiplication_wrapped = step.multiplication_wrapped != 0;
  out.addition_wrapped       = step.addition_wrapped != 0;
  return out;
}

} // namespace

LCG64Step lcg64_step(std::uint64_t state, std::uint64_t multiplier, std::uint64_t increment) noexcept {
  return from_c(datamunge_random_lcg64_step(state, multiplier, increment));
}

LCG64Trace lcg64_trace(LinearCongruential64& generator, std::size_t count, std::size_t max_entries) {
  base::check(datamunge_random_lcg64_trace(generator.native(), 0, 0, nullptr));
  if (count == std::numeric_limits<std::size_t>::max() || count > std::vector<LCG64Step>{}.max_size() ||
      (max_entries && count + 1 > max_entries))
    base::check(datamunge_error(DATAMUNGE_LENGTH_ERROR, "LCG complete trace count/quota"));
  LCG64Trace out;
  out.captured_entries = count + 1;
  out.initial_state    = generator.state();
  std::vector<datamunge_random_LCG64Step> steps(count);
  base::check(datamunge_random_lcg64_trace(generator.native(), count, max_entries, steps.data()));
  out.steps.reserve(count);
  for (const auto& s : steps) out.steps.push_back(from_c(s));
  out.final_state = generator.state();
  return out;
}

LCG64Jump lcg64_jump(std::uint64_t state, std::uint64_t multiplier, std::uint64_t increment, std::uint64_t count) {
  LCG64Jump out;
  out.before     = state;
  out.multiplier = multiplier;
  out.increment  = increment;
  out.count      = count;
  datamunge_random_LCG64JumpStage stages[64];
  std::size_t n = 0;
  out.after = datamunge_random_lcg64_jump(state, multiplier, increment, count, stages, &n);
  out.stages.reserve(64);
  for (std::size_t i = 0; i < n; ++i) {
    const auto& s = stages[i];
    LCG64JumpStage stage;
    stage.remaining              = s.remaining;
    stage.applied                = s.applied != 0;
    stage.power_multiplier       = s.power_multiplier;
    stage.power_increment        = s.power_increment;
    stage.accumulated_multiplier = s.accumulated_multiplier;
    stage.accumulated_increment  = s.accumulated_increment;
    stage.squared_multiplier     = s.squared_multiplier;
    stage.squared_increment      = s.squared_increment;
    out.stages.push_back(stage);
  }
  return out;
}

LCG64LowBitOrbit lcg64_low_bits_orbit(std::uint64_t seed, std::uint64_t multiplier, std::uint64_t increment,
                                      unsigned bits, std::size_t max_steps) {
  std::uint64_t dummy = 0;
  std::size_t count = 0, offset = 0, period = 0;
  int complete = 0;
  // Validate before sizing the buffer (max_steps + 1 residues).
  base::check(datamunge_random_lcg64_low_bits_orbit(seed, multiplier, increment, bits,
                                                     max_steps <= 1048576 ? 0 : max_steps, &dummy, &count, &complete,
                                                     &offset, &period));
  LCG64LowBitOrbit out;
  out.bits       = bits;
  out.multiplier = multiplier;
  out.increment  = increment;
  out.states.resize(max_steps + 1);
  base::check(datamunge_random_lcg64_low_bits_orbit(seed, multiplier, increment, bits, max_steps,
                                                     out.states.data(), &count, &complete, &out.repeat_offset,
                                                     &out.period));
  out.states.resize(count);
  out.complete = complete != 0;
  return out;
}
} // namespace datamunge::random
