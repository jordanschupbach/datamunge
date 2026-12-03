/// @file steinhaus_johnson_trotter.cpp
/// @brief C++ wrapper over the C largest-mobile generator (steinhaus_johnson_trotter.h).
#include <datamunge/algorithms/steinhaus_johnson_trotter.h>
#include <datamunge/algorithms/steinhaus_johnson_trotter.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Run the C generator and convert its owned stream.
SJTRun run(std::size_t n, const SJTOptions& o, bool capture) {
  const datamunge_algorithms_SJTOptions opts{
      o.max_permutations, o.max_output_values, o.max_mobile_tests, o.max_history_values};
  datamunge_algorithms_SJTRun c{};
  base::check(capture ? datamunge_algorithms_sjt_trace(n, &opts, &c) : datamunge_algorithms_sjt_run(n, &opts, &c));
  struct Guard {
    datamunge_algorithms_SJTRun* p;
    ~Guard() { datamunge_algorithms_SJTRun_free(p); }
  } guard{&c};
  SJTRun r;
  r.permutations.reserve(c.permutation_count);
  for (std::size_t k = 0; k < c.permutation_count; ++k)
    r.permutations.emplace_back(c.permutations + k * n, c.permutations + (k + 1) * n);
  r.value_positions.resize(n + 1);
  for (std::size_t value = 1; value <= n; ++value) {
    auto& v = r.value_positions[value];
    v.reserve(c.permutation_count);
    for (std::size_t k = 0; k < c.permutation_count; ++k) v.push_back(c.value_positions[k * n + value - 1]);
  }
  r.mobile_tests    = c.mobile_tests;
  r.adjacent_swaps  = c.adjacent_swaps;
  r.direction_flips = c.direction_flips;
  r.history.reserve(c.history_count);
  for (std::size_t k = 0; k < c.history_count; ++k) {
    const auto& s = c.history[k];
    r.history.push_back({s.permutation_index, s.mobile, s.from, s.to,
                         std::vector<int>(s.directions, s.directions + n + 1)});
  }
  return r;
}
} // namespace
SJTRun sjt_run(std::size_t n, const SJTOptions& o) {
  return run(n, o, false);
}
SJTRun sjt_trace(std::size_t n, const SJTOptions& o) {
  return run(n, o, true);
}
std::vector<std::vector<int>> sjt_permutations(std::size_t n) {
  return sjt_run(n).permutations;
}
} // namespace datamunge::algorithms
