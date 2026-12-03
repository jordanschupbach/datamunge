/// @file match_rating.cpp
/// @brief C++ wrapper over the C Match Rating Approach (datamunge/algorithms/match_rating.h).

#include <datamunge/algorithms/match_rating.h>
#include <datamunge/algorithms/match_rating.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Copies C codex phases.
MatchRatingCodexAnalysis from_c(const datamunge_algorithms_MatchRatingCodexAnalysis& a) {
  MatchRatingCodexAnalysis out;
  out.normalized.assign(a.normalized ? a.normalized : "", a.normalized_size);
  out.stripped.assign(a.stripped ? a.stripped : "", a.stripped_size);
  out.codex.assign(a.codex, a.codex_size);
  return out;
}
/// @brief Copies a C codex trace.
MatchRatingCodexTrace from_c(const datamunge_algorithms_MatchRatingCodexTrace& t) {
  MatchRatingCodexTrace out;
  out.input.assign(t.input ? t.input : "", t.input_size);
  out.analysis = from_c(t.analysis);
  out.steps.reserve(t.step_count);
  for (std::size_t i = 0; i < t.step_count; ++i) {
    const auto& s = t.steps[i];
    out.steps.push_back(
        {s.index, s.raw, s.alphabetic, s.upper, s.previous, s.first, s.kept, s.before, s.after});
  }
  out.captured_entries = t.captured_entries;
  return out;
}
/// @brief Copies a C comparison.
MatchRatingAnalysis from_c(const datamunge_algorithms_MatchRatingAnalysis& a) {
  MatchRatingAnalysis out;
  out.result      = {a.result.comparable, a.result.similarity, a.result.min_rating, a.result.match};
  out.codex_a     = a.codex_a;
  out.codex_b     = a.codex_b;
  out.residual_a  = a.residual_a;
  out.residual_b  = a.residual_b;
  out.unmatched_a = a.unmatched_a;
  out.unmatched_b = a.unmatched_b;
  return out;
}
} // namespace
std::string match_rating_codex(const std::string& name) {
  return match_rating_codex_analyze(name).codex;
}
MatchRatingCodexAnalysis match_rating_codex_analyze(const std::string& name) {
  struct Owner {
    datamunge_algorithms_MatchRatingCodexAnalysis a{};
    ~Owner() { datamunge_algorithms_MatchRatingCodexAnalysis_free(&a); }
  } o;
  base::check(datamunge_algorithms_match_rating_codex_analyze(name.data(), name.size(), &o.a));
  return from_c(o.a);
}
MatchRatingCodexTrace match_rating_codex_trace(const std::string& name, std::size_t limit) {
  struct Owner {
    datamunge_algorithms_MatchRatingCodexTrace t{};
    ~Owner() { datamunge_algorithms_MatchRatingCodexTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_match_rating_codex_trace(name.data(), name.size(), limit, &o.t));
  return from_c(o.t);
}
MatchRatingResult match_rating_comparison(const std::string& a, const std::string& b) {
  return match_rating_analyze(a, b).result;
}
MatchRatingAnalysis match_rating_analyze(const std::string& a, const std::string& b) {
  datamunge_algorithms_MatchRatingAnalysis r{};
  base::check(datamunge_algorithms_match_rating_analyze(a.data(), a.size(), b.data(), b.size(), &r));
  return from_c(r);
}
MatchRatingTrace match_rating_trace(const std::string& a, const std::string& b, std::size_t limit) {
  struct Owner {
    datamunge_algorithms_MatchRatingTrace t{};
    ~Owner() { datamunge_algorithms_MatchRatingTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_match_rating_trace(a.data(), a.size(), b.data(), b.size(), limit, &o.t));
  MatchRatingTrace out;
  out.a        = from_c(o.t.a);
  out.b        = from_c(o.t.b);
  out.analysis = from_c(o.t.analysis);
  out.cancellations.reserve(o.t.cancellation_count);
  for (std::size_t i = 0; i < o.t.cancellation_count; ++i) {
    const auto& c = o.t.cancellations[i];
    out.cancellations.push_back(
        {c.reverse, c.index, c.a, c.b, c.equal, c.before_a, c.before_b, c.after_a, c.after_b});
  }
  out.captured_entries = o.t.captured_entries;
  return out;
}
std::vector<std::pair<std::string, std::string>> match_rating_demo_pairs() {
  std::size_t count = 0;
  const auto* pairs = datamunge_algorithms_match_rating_demo_pairs(&count);
  std::vector<std::pair<std::string, std::string>> out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i)
    out.emplace_back(pairs[i].first, pairs[i].second);
  return out;
}
} // namespace datamunge::algorithms
