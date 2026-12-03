/// @file sundaram_sieve.cpp
/// @brief C++ wrapper over the C odd-composite strikes (sundaram_sieve.h).
#include <datamunge/algorithms/sundaram_sieve.h>
#include <datamunge/algorithms/sundaram_sieve.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Run the C sieve and convert its owned result.
SundaramRun execute(std::uint64_t limit, const SundaramOptions& o, bool capture) {
  const datamunge_algorithms_SundaramOptions co{o.max_odd_cells, o.max_strikes, o.max_records};
  datamunge_algorithms_SundaramRun           c{};
  base::check(capture ? datamunge_algorithms_sundaram_trace(limit, &co, &c)
                      : datamunge_algorithms_sundaram_run(limit, &co, &c));
  struct Guard {
    datamunge_algorithms_SundaramRun* p;
    ~Guard() { datamunge_algorithms_SundaramRun_free(p); }
  } guard{&c};
  SundaramRun r;
  r.primes.assign(c.primes, c.primes + c.prime_count);
  r.marked.assign(c.marked, c.marked + c.marked_count);
  r.strikes      = c.strikes;
  r.first_marks  = c.first_marks;
  r.output_tests = c.output_tests;
  r.steps.reserve(c.step_count);
  for (std::size_t k = 0; k < c.step_count; ++k)
    r.steps.push_back({c.steps[k].i, c.steps[k].j, c.steps[k].index, c.steps[k].newly_marked});
  return r;
}
} // namespace
SundaramRun sundaram_run(std::uint64_t limit, const SundaramOptions& options) {
  return execute(limit, options, false);
}
SundaramRun sundaram_trace(std::uint64_t limit, const SundaramOptions& options) {
  return execute(limit, options, true);
}
std::vector<std::uint64_t> sundaram_primes(std::uint64_t limit) {
  return sundaram_run(limit).primes;
}
} // namespace datamunge::algorithms
