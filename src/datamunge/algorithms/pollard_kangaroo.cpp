/// @file pollard_kangaroo.cpp
/// @brief C++ wrappers over the C Pollard kangaroo API (pollard_kangaroo.h).
#include <datamunge/algorithms/pollard_kangaroo.h>
#include <datamunge/algorithms/pollard_kangaroo.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
using U128 = unsigned __int128;
U128 wide(datamunge_algorithms_KangarooU128 v) {
  return (static_cast<U128>(v.high) << 64) | v.low;
}
datamunge_algorithms_KangarooOptions copt(const KangarooOptions& o) {
  return {o.max_jumps, o.max_trace_records, o.max_attempts};
}
KangarooResult convert(const datamunge_algorithms_KangarooResult& r) {
  return {r.x, r.found, r.jumps};
}
KangarooRun convert(const datamunge_algorithms_KangarooRun& r) {
  return {convert(r.result), r.attempts, r.power_calls, r.tame_assignments, r.trail_overwrites, r.wild_lookups};
}
} // namespace
KangarooResult pollard_kangaroo(std::uint64_t g, std::uint64_t h, std::uint64_t P, std::uint64_t a, std::uint64_t b, std::uint64_t seed) {
  datamunge_algorithms_KangarooResult r{};
  base::check(datamunge_algorithms_pollard_kangaroo(g, h, P, a, b, seed, &r));
  return convert(r);
}
KangarooRun
pollard_kangaroo_run(std::uint64_t g, std::uint64_t h, std::uint64_t P, std::uint64_t a, std::uint64_t b, std::uint64_t seed, KangarooOptions options) {
  datamunge_algorithms_KangarooRun r{};
  base::check(datamunge_algorithms_pollard_kangaroo_run(g, h, P, a, b, seed, copt(options), &r));
  return convert(r);
}
KangarooTrace
pollard_kangaroo_trace(std::uint64_t g, std::uint64_t h, std::uint64_t P, std::uint64_t a, std::uint64_t b, std::uint64_t seed, KangarooOptions options) {
  datamunge_algorithms_KangarooTrace c{};
  base::check(datamunge_algorithms_pollard_kangaroo_trace(g, h, P, a, b, seed, copt(options), &c));
  base::Handle<datamunge_algorithms_KangarooTrace, datamunge_algorithms_KangarooTrace_free> owned(&c);
  KangarooTrace t;
  t.run = convert(c.run);
  t.table.reserve(c.table_count);
  for (std::size_t i = 0; i < c.table_count; ++i) {
    const auto& e = c.table[i];
    t.table.push_back({e.attempt, e.index, e.step, e.power});
  }
  t.jumps.reserve(c.jump_count);
  for (std::size_t i = 0; i < c.jump_count; ++i) {
    const auto& j = c.jumps[i];
    t.jumps.push_back(
        {j.attempt, j.wild, j.before, j.after, j.slot, j.step, wide(j.distance_after), wide(j.trail_exponent_after)});
  }
  t.collisions.reserve(c.collision_count);
  for (std::size_t i = 0; i < c.collision_count; ++i) {
    const auto& k = c.collisions[i];
    t.collisions.push_back(
        {k.attempt, k.point, wide(k.tame_exponent), wide(k.wild_distance), k.in_interval, k.candidate, k.verified});
  }
  return t;
}
} // namespace datamunge::algorithms
