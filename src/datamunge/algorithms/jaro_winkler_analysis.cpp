/// @file jaro_winkler_analysis.cpp
/// @brief C++ ownership adapters for native ranking and accepted match diagrams.
#include <datamunge/algorithms/jaro_winkler_analysis.h>

#include <datamunge/algorithms/jaro_winkler_analysis.hpp>

#include "../plot/detail/builder.hpp"
#include "../plot/detail/diagram.hpp"

namespace datamunge::algorithms {
namespace {

static_assert(
    static_cast<int>(JaroWinklerPhase::Candidate) == DATAMUNGE_ALGORITHMS_JARO_WINKLER_CANDIDATE);
static_assert(static_cast<int>(JaroWinklerPhase::Order) == DATAMUNGE_ALGORITHMS_JARO_WINKLER_ORDER);
static_assert(
    static_cast<int>(JaroWinklerPhase::Prefix) == DATAMUNGE_ALGORITHMS_JARO_WINKLER_PREFIX);

/// @brief Borrow one recorded inspection without copying the trace ahead of display admission.
datamunge_algorithms_JaroWinklerEvent read(const void* user, std::size_t index) noexcept {
  const auto& events = *static_cast<const std::vector<JaroWinklerEvent>*>(user);
  const auto& e      = events[index];
  return {
      static_cast<datamunge_algorithms_JaroWinklerPhase>(e.phase),
      e.first_index,
      e.second_index,
      e.occupied,
      e.compared,
      e.first_byte,
      e.second_byte,
      e.equal};
}

/// @brief Preserve the single-pass score and work fields in public C++ form.
JaroWinklerRun score(const datamunge_algorithms_JaroWinklerRun& r) {
  return {
      r.jaro,
      r.winkler,
      r.window,
      r.matches,
      r.order_mismatches,
      r.prefix,
      {r.work.candidate_slots,
       r.work.candidate_byte_tests,
       r.work.order_byte_tests,
       r.work.prefix_byte_tests}};
}

} // namespace

std::vector<std::pair<std::string, std::string>> jaro_winkler_name_pairs() {
  std::size_t count{};
  const auto* pairs = datamunge_algorithms_jaro_winkler_name_pairs(&count);
  std::vector<std::pair<std::string, std::string>> out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i)
    out.emplace_back(
        std::string(pairs[i].first.data, pairs[i].first.size),
        std::string(pairs[i].second.data, pairs[i].second.size));
  return out;
}

graphics::Diagram jaro_winkler_match_diagram(
    const JaroWinklerTrace& trace,
    std::size_t             max_total_bytes) {
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_algorithms_jaro_winkler_match_diagram(
      base::text(trace.first),
      base::text(trace.second),
      trace.run.matches,
      trace.events.size(),
      read,
      &trace.events,
      max_total_bytes,
      &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

std::vector<JaroWinklerRankedName> jaro_winkler_rank(
    const std::vector<std::string>& candidates,
    const std::string&              query,
    std::size_t                     k,
    double                          prefix_scale,
    JaroWinklerRankLimits           limits) {
  const graphics::detail::TextArray           names(candidates);
  datamunge_algorithms_JaroWinklerRankedName* native = nullptr;
  std::size_t                                 count{};
  base::check(datamunge_algorithms_jaro_winkler_rank(
      names.data(),
      names.size(),
      base::text(query),
      k,
      prefix_scale,
      {limits.max_candidates, limits.max_total_bytes},
      &native,
      &count));
  const base::CBuffer<datamunge_algorithms_JaroWinklerRankedName> owner(native);
  std::vector<JaroWinklerRankedName>                              out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i)
    out.push_back({native[i].index, candidates[native[i].index], score(native[i].score)});
  return out;
}

} // namespace datamunge::algorithms
