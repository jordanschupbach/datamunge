/// @file lis.cpp
/// @brief C++ wrapper over the C strict minimal-tail LIS (datamunge/algorithms/lis.h).
#include <datamunge/algorithms/lis.h>
#include <datamunge/algorithms/lis.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Copies a C analysis.
LISAnalysis from_c(const datamunge_algorithms_LISAnalysis& a) {
  LISAnalysis out;
  out.sequence.assign(a.sequence, a.sequence + a.length);
  out.indices.assign(a.indices, a.indices + a.length);
  out.work = {a.work.comparisons, a.work.appends, a.work.replacements, a.work.backtrack};
  return out;
}
/// @brief Owns a C analysis.
struct AnalysisOwner {
  datamunge_algorithms_LISAnalysis a{};
  ~AnalysisOwner() { datamunge_algorithms_LISAnalysis_free(&a); }
};
/// @brief Owns a C trace.
struct TraceOwner {
  datamunge_algorithms_LISTrace t{};
  ~TraceOwner() { datamunge_algorithms_LISTrace_free(&t); }
};
} // namespace
std::vector<int> longest_increasing_subsequence(const std::vector<int>& input) {
  return lis_analyze(input).sequence;
}
LISAnalysis lis_analyze(const std::vector<int>& input) {
  AnalysisOwner o;
  base::check(datamunge_algorithms_lis_analyze(input.data(), input.size(), &o.a));
  return from_c(o.a);
}
LISTrace lis_trace(const std::vector<int>& input, std::size_t max_entries) {
  TraceOwner o;
  base::check(datamunge_algorithms_lis_trace(input.data(), input.size(), max_entries, &o.t));
  const auto& t = o.t;
  LISTrace out;
  out.input.assign(t.input, t.input + t.input_count);
  out.predecessor.assign(t.predecessor, t.predecessor + t.input_count);
  out.final_tails.assign(t.final_tails, t.final_tails + t.final_tail_count);
  out.probes.reserve(t.probe_count);
  for (std::size_t i = 0; i < t.probe_count; ++i) {
    const auto& p = t.probes[i];
    out.probes.push_back({p.input_index, p.low, p.high, p.middle, p.tail_index, p.tail_value, p.less});
  }
  out.insertions.reserve(t.insertion_count);
  for (std::size_t i = 0; i < t.insertion_count; ++i) {
    const auto&  r = t.insertions[i];
    LISInsertion x;
    x.input_index  = r.input_index;
    x.length_class = r.length_class;
    x.predecessor  = r.predecessor;
    x.before.assign(r.before, r.before + r.before_count);
    x.after.assign(r.after, r.after + r.after_count);
    out.insertions.push_back(std::move(x));
  }
  out.analysis         = from_c(t.analysis);
  out.captured_entries = t.captured_entries;
  return out;
}
} // namespace datamunge::algorithms
