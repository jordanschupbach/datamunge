/// @file stable_matching.cpp
/// @brief C++ wrapper over the C deferred-acceptance kernels (stable_matching.h).
#include <datamunge/algorithms/stable_matching.h>
#include <datamunge/algorithms/stable_matching.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
#include <utility>
namespace datamunge::algorithms {
/// @brief Private shape checks and C/C++ conversions.
namespace stable_matching_detail {
/// @brief Row-shape checks the flat C layout cannot express, then the flattened tables.
struct Flat {
  std::size_t              n{};
  std::vector<std::size_t> p, r;
};
/// @brief Check equal sides and complete rows, then flatten both tables row-major.
/// @param p Proposer rows.
/// @param r Reviewer rows.
/// @return Flat tables.
/// @throws std::invalid_argument Unequal sides or incomplete rows.
Flat flatten(const StablePreferences& p, const StablePreferences& r) {
  const auto n = p.size();
  if (r.size() != n)
    throw std::invalid_argument("gale_shapley: unequal side sizes");
  for (const auto* side : {&p, &r})
    for (const auto& row : *side)
      if (row.size() != n)
        throw std::invalid_argument("gale_shapley: complete rows required");
  Flat f;
  f.n = n;
  f.p.reserve(n * n);
  f.r.reserve(n * n);
  for (const auto& row : p) f.p.insert(f.p.end(), row.begin(), row.end());
  for (const auto& row : r) f.r.insert(f.r.end(), row.begin(), row.end());
  return f;
}
/// @brief Rows of a flat n x n table.
StablePreferences rows(const std::size_t* data, std::size_t n) {
  StablePreferences out(n);
  for (std::size_t a = 0; a < n; ++a) out[a].assign(data + a * n, data + a * n + n);
  return out;
}
/// @brief Take ownership of a C result.
StableMatchingResult take(datamunge_algorithms_StableMatchingResult& c) {
  StableMatchingResult out;
  out.proposer_match.assign(c.proposer_match, c.proposer_match + c.proposer_size);
  out.reviewer_match.assign(c.reviewer_match, c.reviewer_match + c.reviewer_size);
  out.proposals = c.proposals;
  datamunge_algorithms_StableMatchingResult_free(&c);
  return out;
}
/// @brief Copy C work counters.
GaleShapleyWork work(const datamunge_algorithms_GaleShapleyWork& w) {
  return {w.rank_entries, w.proposals, w.accepted_free, w.replacements, w.rejections,
          w.queue_pushes, w.queue_pops, w.peak_free, w.next_choice_advances};
}
/// @brief Take ownership of a C profile.
StableMatchingProfile take(datamunge_algorithms_StableMatchingProfile& c) {
  StableMatchingProfile out{rows(c.proposer_preferences, c.n), rows(c.reviewer_preferences, c.n)};
  datamunge_algorithms_StableMatchingProfile_free(&c);
  return out;
}
} // namespace stable_matching_detail
namespace smd = stable_matching_detail;
StableMatchingResult gale_shapley(
    const StablePreferences& proposer_preferences,
    const StablePreferences& reviewer_preferences) {
  return gale_shapley_work(proposer_preferences, reviewer_preferences).result;
}
GaleShapleyRun gale_shapley_work(
    const StablePreferences& proposer_preferences,
    const StablePreferences& reviewer_preferences) {
  const auto                                f = smd::flatten(proposer_preferences, reviewer_preferences);
  datamunge_algorithms_StableMatchingResult c{};
  datamunge_algorithms_GaleShapleyWork      w{};
  base::check(datamunge_algorithms_gale_shapley(f.p.data(), f.r.data(), f.n, &c, &w));
  GaleShapleyRun out;
  out.result = smd::take(c);
  out.work   = smd::work(w);
  return out;
}
std::size_t gale_shapley_proposal_bound(std::size_t n) {
  std::size_t out = 0;
  base::check(datamunge_algorithms_gale_shapley_proposal_bound(n, &out));
  return out;
}
std::size_t gale_shapley_trace_entries(std::size_t n) {
  std::size_t out = 0;
  base::check(datamunge_algorithms_gale_shapley_trace_entries(n, &out));
  return out;
}
GaleShapleyTrace gale_shapley_trace(
    const StablePreferences& proposer_preferences,
    const StablePreferences& reviewer_preferences,
    std::size_t              max_entries) {
  const auto f = smd::flatten(proposer_preferences, reviewer_preferences);
  datamunge_algorithms_GaleShapleyTrace c{};
  base::check(datamunge_algorithms_gale_shapley_trace(f.p.data(), f.r.data(), f.n, max_entries, &c));
  struct Guard {
    datamunge_algorithms_GaleShapleyTrace* p;
    ~Guard() { datamunge_algorithms_GaleShapleyTrace_free(p); }
  } guard{&c};
  const auto       n = c.n;
  GaleShapleyTrace out;
  out.result.proposer_match.assign(c.result.proposer_match, c.result.proposer_match + c.result.proposer_size);
  out.result.reviewer_match.assign(c.result.reviewer_match, c.result.reviewer_match + c.result.reviewer_size);
  out.result.proposals    = c.result.proposals;
  out.work                = smd::work(c.work);
  out.proposer_preferences = smd::rows(c.proposer_preferences, n);
  out.reviewer_preferences = smd::rows(c.reviewer_preferences, n);
  out.reviewer_rank        = smd::rows(c.reviewer_rank, n);
  out.events.reserve(c.event_count);
  for (std::size_t k = 0; k < c.event_count; ++k) {
    const auto&      e = c.events[k];
    GaleShapleyEvent x;
    x.number     = e.number;
    x.proposer   = e.proposer;
    x.reviewer   = e.reviewer;
    x.held       = e.held;
    x.newly_free = e.newly_free;
    x.decision   = e.decision;
    x.next_choice.assign(e.next_choice, e.next_choice + n);
    x.proposer_match.assign(e.proposer_match, e.proposer_match + n);
    x.reviewer_match.assign(e.reviewer_match, e.reviewer_match + n);
    x.queue_before.assign(e.queue_before, e.queue_before + e.queue_before_size);
    x.queue_after.assign(e.queue_after, e.queue_after + e.queue_after_size);
    out.events.push_back(std::move(x));
  }
  out.captured_entries = c.captured_entries;
  return out;
}
bool is_stable(
    const StableMatchingResult& matching,
    const StablePreferences&    proposer_preferences,
    const StablePreferences&    reviewer_preferences) {
  const auto f   = smd::flatten(proposer_preferences, reviewer_preferences);
  bool       out = false;
  base::check(datamunge_algorithms_is_stable(
      matching.proposer_match.data(), matching.proposer_match.size(), matching.reviewer_match.data(),
      matching.reviewer_match.size(), f.p.data(), f.r.data(), f.n, &out));
  return out;
}
StabilityDiagnostics stable_matching_diagnostics(
    const StableMatchingResult& matching,
    const StablePreferences&    proposer_preferences,
    const StablePreferences&    reviewer_preferences,
    std::size_t                 max_pairs) {
  const auto                                f = smd::flatten(proposer_preferences, reviewer_preferences);
  datamunge_algorithms_StabilityDiagnostics c{};
  base::check(datamunge_algorithms_stable_matching_diagnostics(
      matching.proposer_match.data(), matching.proposer_match.size(), matching.reviewer_match.data(),
      matching.reviewer_match.size(), f.p.data(), f.r.data(), f.n, max_pairs, &c));
  StabilityDiagnostics out;
  out.feasible       = c.feasible;
  out.complete       = c.complete;
  out.stable         = c.stable;
  out.pairs_examined = c.pairs_examined;
  out.blocking_pairs.reserve(c.blocking_pair_count);
  for (std::size_t k = 0; k < c.blocking_pair_count; ++k) {
    const auto& b = c.blocking_pairs[k];
    out.blocking_pairs.push_back({b.proposer, b.reviewer, b.proposer_rank, b.reviewer_rank,
                                  b.proposer_partner_rank, b.reviewer_partner_rank});
  }
  datamunge_algorithms_StabilityDiagnostics_free(&c);
  return out;
}
StableMatchingResult reverse_stable_matching(const StableMatchingResult& matching) {
  datamunge_algorithms_StableMatchingResult c{};
  base::check(datamunge_algorithms_reverse_stable_matching(
      matching.proposer_match.data(), matching.proposer_match.size(), matching.reviewer_match.data(),
      matching.reviewer_match.size(), matching.proposals, &c));
  return smd::take(c);
}
StableMatchingRanks stable_matching_ranks(
    const StableMatchingResult& matching,
    const StablePreferences&    proposer_preferences,
    const StablePreferences&    reviewer_preferences) {
  const auto                               f = smd::flatten(proposer_preferences, reviewer_preferences);
  datamunge_algorithms_StableMatchingRanks c{};
  base::check(datamunge_algorithms_stable_matching_ranks(
      matching.proposer_match.data(), matching.proposer_match.size(), matching.reviewer_match.data(),
      matching.reviewer_match.size(), f.p.data(), f.r.data(), f.n, &c));
  StableMatchingRanks out;
  out.proposer_ranks.assign(c.proposer_ranks, c.proposer_ranks + c.n);
  out.reviewer_ranks.assign(c.reviewer_ranks, c.reviewer_ranks + c.n);
  out.proposer_first_choices = c.proposer_first_choices;
  out.reviewer_first_choices = c.reviewer_first_choices;
  out.has_agents             = c.has_agents;
  out.proposer_mean          = c.proposer_mean;
  out.reviewer_mean          = c.reviewer_mean;
  datamunge_algorithms_StableMatchingRanks_free(&c);
  return out;
}
std::size_t stable_matching_permutations(std::size_t n) {
  std::size_t out = 0;
  base::check(datamunge_algorithms_stable_matching_permutations(n, &out));
  return out;
}
StableMatchingEnumeration enumerate_stable_matchings(
    const StablePreferences& proposer_preferences,
    const StablePreferences& reviewer_preferences,
    std::size_t              max_permutations) {
  const auto f = smd::flatten(proposer_preferences, reviewer_preferences);
  datamunge_algorithms_StableMatchingEnumeration c{};
  base::check(datamunge_algorithms_enumerate_stable_matchings(f.p.data(), f.r.data(), f.n, max_permutations, &c));
  StableMatchingEnumeration out;
  out.candidates_tested = c.candidates_tested;
  out.pairs_examined    = c.pairs_examined;
  out.matchings.reserve(c.matching_count);
  for (std::size_t k = 0; k < c.matching_count; ++k) {
    StableMatchingResult m;
    m.proposer_match.assign(c.proposer_matches + k * c.n, c.proposer_matches + (k + 1) * c.n);
    m.reviewer_match.assign(c.reviewer_matches + k * c.n, c.reviewer_matches + (k + 1) * c.n);
    out.matchings.push_back(std::move(m));
  }
  datamunge_algorithms_StableMatchingEnumeration_free(&c);
  return out;
}
StableMatchingProfile stable_matching_common_preferences(std::size_t n, std::size_t max_entries) {
  datamunge_algorithms_StableMatchingProfile c{};
  base::check(datamunge_algorithms_stable_matching_common_preferences(n, max_entries, &c));
  return smd::take(c);
}
StableMatchingProfile stable_matching_mutual_first_preferences(
    std::size_t n,
    std::size_t max_entries) {
  datamunge_algorithms_StableMatchingProfile c{};
  base::check(datamunge_algorithms_stable_matching_mutual_first_preferences(n, max_entries, &c));
  return smd::take(c);
}
StableMatchingProfile stable_matching_example_preferences() {
  datamunge_algorithms_StableMatchingProfile c{};
  base::check(datamunge_algorithms_stable_matching_example_preferences(&c));
  return smd::take(c);
}
} // namespace datamunge::algorithms
