/// @file jump_search.cpp
/// @brief C++ wrapper over the C jump search (jump_search.h).
#include <datamunge/algorithms/jump_search.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts a C schedule.
JumpSearchSchedule convert(const datamunge_algorithms_JumpSearchSchedule& s) {
  return {s.length, s.block_size, s.block_count, s.max_probes};
}
/// @brief Converts a C analysis.
JumpSearchAnalysis convert(const datamunge_algorithms_JumpSearchAnalysis& a) {
  JumpSearchAnalysis out;
  out.result   = {a.result.found, a.result.index, a.result.probes};
  out.schedule = convert(a.schedule);
  out.work     = {a.work.block_reads, a.work.scan_reads, a.work.greater_tests};
  return out;
}
} // namespace
JumpSearchSchedule jump_search_schedule(std::size_t n) {
  datamunge_algorithms_JumpSearchSchedule s{};
  base::check(datamunge_algorithms_jump_search_schedule(n, &s));
  return convert(s);
}
SearchResult jump_search(const std::vector<int>& a, int key) {
  return jump_search_analyze(a, key).result;
}
JumpSearchAnalysis jump_search_analyze(const std::vector<int>& a, int key) {
  datamunge_algorithms_JumpSearchAnalysis r{};
  base::check(datamunge_algorithms_jump_search_analyze(a.data(), a.size(), key, &r));
  return convert(r);
}
JumpSearchTrace jump_search_trace(const std::vector<int>& a, int key, std::size_t cap) {
  datamunge_algorithms_JumpSearchTrace t{};
  base::check(datamunge_algorithms_jump_search_trace(a.data(), a.size(), key, cap, &t));
  base::CBuffer<datamunge_algorithms_JumpSearchProbe> hold(t.probes);
  JumpSearchTrace out;
  out.analysis = convert(t.analysis);
  out.probes.reserve(t.probe_count);
  for (std::size_t i = 0; i < t.probe_count; ++i) {
    const auto& p = t.probes[i];
    out.probes.push_back({p.block_begin, p.block_end, p.index, p.value, static_cast<JumpSearchAction>(p.action)});
  }
  return out;
}
} // namespace datamunge::algorithms
