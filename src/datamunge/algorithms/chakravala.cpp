/// @file chakravala.cpp
/// @brief C++ wrapper over the C chakravala solver (chakravala.h).
#include "int128_bridge.hpp"

#include <datamunge/algorithms/chakravala.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts a C state.
ChakravalaState convert(const datamunge_algorithms_ChakravalaState& s) { return {wide_bridge::to_signed(s.a), wide_bridge::to_signed(s.b), wide_bridge::to_signed(s.k)}; }
/// @brief Converts a C solution.
PellSolution convert(const datamunge_algorithms_PellSolution& s) { return {wide_bridge::to_signed(s.x), wide_bridge::to_signed(s.y), s.found}; }
} // namespace
PellSolution chakravala(std::uint64_t N) {
  datamunge_algorithms_PellSolution s{};
  base::check(datamunge_algorithms_chakravala(N, &s));
  return convert(s);
}
ChakravalaTrace chakravala_trace(std::uint64_t N,std::size_t max_steps) {
  datamunge_algorithms_ChakravalaTrace t{};
  base::check(datamunge_algorithms_chakravala_trace(N, max_steps, &t));
  base::CBuffer<datamunge_algorithms_ChakravalaStep> hold(t.steps);
  ChakravalaTrace out;
  out.N = t.N;
  out.initial = convert(t.initial);
  out.steps.reserve(t.step_count);
  for (std::size_t i = 0; i < t.step_count; ++i) {
    const auto& s = t.steps[i];
    const auto& c = s.choice;
    out.steps.push_back({convert(s.before),
                         {c.modulus, c.residue, c.below, c.above, wide_bridge::to_unsigned(c.below_error), wide_bridge::to_unsigned(c.above_error), c.chosen},
                         convert(s.after)});
  }
  out.solution = convert(t.solution);
  return out;
}
bool pell_is_solution(std::uint64_t N,const PellSolution& solution) noexcept {
  const datamunge_algorithms_PellSolution s{wide_bridge::from_signed(solution.x), wide_bridge::from_signed(solution.y), solution.found};
  return datamunge_algorithms_pell_is_solution(N, &s);
}
} // namespace datamunge::algorithms
