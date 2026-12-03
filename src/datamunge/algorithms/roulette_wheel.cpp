/// @file roulette_wheel.cpp
/// @brief C++ wrappers over the C strict-upper-CDF selection kernel (roulette_wheel.h).
#include <datamunge/algorithms/roulette_wheel.h>
#include <datamunge/algorithms/roulette_wheel.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical fitness-proportionate selection implementation.
namespace datamunge::algorithms {
namespace {
/// @brief Run the C kernel and convert the owned result.
RouletteRun solve(
    const std::vector<double>& fitness,
    std::size_t                n,
    std::uint64_t              seed,
    const RouletteOptions&     o,
    bool                       capture) {
  datamunge_algorithms_RouletteRun c{};
  base::check(datamunge_algorithms_roulette_wheel_run(
      fitness.data(), fitness.size(), n, seed, {o.max_population, o.max_draws, o.max_trace_entries}, capture ? 1 : 0,
      &c));
  struct Free {
    datamunge_algorithms_RouletteRun* r;
    ~Free() { datamunge_algorithms_RouletteRun_free(r); }
  } guard{&c};
  RouletteRun out;
  out.picks.assign(c.picks, c.picks + c.picks_size);
  out.counts.assign(c.counts, c.counts + c.population);
  out.cumulative.assign(c.cumulative, c.cumulative + c.population);
  out.total       = c.total;
  out.scaled      = c.scaled;
  out.comparisons = c.comparisons;
  out.draws.reserve(c.draws_size);
  for (std::size_t i = 0; i < c.draws_size; ++i) {
    const auto& d = c.draws[i];
    out.draws.push_back({d.raw, d.uniform, d.target, d.index, d.lower, d.upper, d.comparisons});
  }
  return out;
}
} // namespace
RouletteRun roulette_wheel_run(
    const std::vector<double>& f,
    std::size_t                n,
    std::uint64_t              s,
    const RouletteOptions&     o) {
  return solve(f, n, s, o, false);
}
RouletteRun roulette_wheel_trace(
    const std::vector<double>& f,
    std::size_t                n,
    std::uint64_t              s,
    const RouletteOptions&     o) {
  return solve(f, n, s, o, true);
}
std::vector<std::size_t>
roulette_wheel_sample(const std::vector<double>& f, int n, std::uint64_t s) {
  if (n < 0)
    throw std::invalid_argument("roulette: negative count");
  return solve(f, static_cast<std::size_t>(n), s, {}, false).picks;
}
} // namespace datamunge::algorithms
