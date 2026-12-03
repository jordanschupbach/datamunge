/// @file pollard_p_minus_one.cpp
/// @brief C++ wrappers over the C Pollard p-1 API (pollard_p_minus_one.h).
#include <datamunge/algorithms/pollard_p_minus_one.h>
#include <datamunge/algorithms/pollard_p_minus_one.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
datamunge_algorithms_PMinusOneOptions copt(const PMinusOneOptions& o) {
  return {o.max_stages, o.max_trace_records};
}
PMinusOneRun convert(const datamunge_algorithms_PMinusOneRun& r) {
  return {r.divisor, static_cast<PMinusOneStop>(r.stop), r.stages};
}
} // namespace
std::uint64_t pollard_p_minus_1(std::uint64_t n, std::uint64_t bound) {
  std::uint64_t out = 0;
  base::check(datamunge_algorithms_pollard_p_minus_1(n, bound, &out));
  return out;
}
PMinusOneRun pollard_p_minus_one_run(std::uint64_t n, std::uint64_t bound, PMinusOneOptions o) {
  datamunge_algorithms_PMinusOneRun r{};
  base::check(datamunge_algorithms_pollard_p_minus_one_run(n, bound, copt(o), &r));
  return convert(r);
}
PMinusOneTrace pollard_p_minus_one_trace(std::uint64_t n, std::uint64_t bound, PMinusOneOptions o) {
  datamunge_algorithms_PMinusOneTrace c{};
  base::check(datamunge_algorithms_pollard_p_minus_one_trace(n, bound, copt(o), &c));
  base::Handle<datamunge_algorithms_PMinusOneTrace, datamunge_algorithms_PMinusOneTrace_free> owned(&c);
  PMinusOneTrace t;
  t.run = convert(c.run);
  t.stages.reserve(c.stage_count);
  for (std::size_t i = 0; i < c.stage_count; ++i)
    t.stages.push_back({c.stages[i].j, c.stages[i].before, c.stages[i].after, c.stages[i].gcd});
  return t;
}
} // namespace datamunge::algorithms
