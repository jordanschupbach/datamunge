/// @file karger.cpp
/// @brief C++ API over the C Karger kernel (datamunge/algorithms/karger.h).
#include <datamunge/algorithms/karger.h>
#include <datamunge/algorithms/karger.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Copies C++ edges into C edges.
/// @param e The C++ edges.
/// @return The C edges.
std::vector<datamunge_algorithms_KargerEdge> to_c(const std::vector<std::pair<std::size_t, std::size_t>>& e) {
  std::vector<datamunge_algorithms_KargerEdge> out;
  out.reserve(e.size());
  for (const auto& [u, v] : e)
    out.push_back({u, v});
  return out;
}
/// @brief Converts a C result.
/// @param r The C result.
/// @return The C++ result.
MinCutResult convert(const datamunge_algorithms_MinCutResult& r) {
  MinCutResult out;
  out.cut_size = r.cut_size;
  out.side_a.assign(r.side_a, r.side_a + r.side_a_size);
  out.side_b.assign(r.side_b, r.side_b + r.side_b_size);
  return out;
}
} // namespace
MinCutResult karger_min_cut(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& e,
    std::size_t                                             b,
    std::uint64_t                                           s) {
  const auto                        edges = to_c(e);
  datamunge_algorithms_MinCutResult r{};
  base::check(datamunge_algorithms_karger_min_cut(n, edges.data(), edges.size(), b, s, &r));
  struct Owner {
    datamunge_algorithms_MinCutResult* p;
    ~Owner() { datamunge_algorithms_MinCutResult_free(p); }
  } owner{&r};
  return convert(r);
}
KargerTrace karger_trace(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& e,
    std::size_t                                             b,
    std::uint64_t                                           s,
    KargerOptions                                           o) {
  const auto                       edges = to_c(e);
  datamunge_algorithms_KargerTrace t{};
  base::check(datamunge_algorithms_karger_trace(
      n, edges.data(), edges.size(), b, s, {o.max_input_records, o.max_trials, o.max_history_records}, &t));
  struct Owner {
    datamunge_algorithms_KargerTrace* p;
    ~Owner() { datamunge_algorithms_KargerTrace_free(p); }
  } owner{&t};
  KargerTrace r;
  r.result           = convert(t.result);
  r.vertex_count     = t.vertex_count;
  r.effective_trials = t.effective_trials;
  r.seed             = t.seed;
  r.edges            = e;
  r.work = {t.work.trials, t.work.contractions, t.work.candidate_edge_checks, t.work.cut_edge_checks,
            t.work.random_draws};
  const std::size_t nv = t.vertex_count;
  r.steps.reserve(t.step_count);
  for (std::size_t i = 0; i < t.step_count; ++i) {
    const auto&   c      = t.steps[i];
    const size_t* labels = t.step_labels + i * nv;
    r.steps.push_back({c.trial, c.groups_before, c.groups_after, c.crossing_count, c.chosen_rank, c.edge_index,
                       c.accepted_word, c.draw_count, std::vector<std::size_t>(labels, labels + nv)});
  }
  r.trials.reserve(t.trial_count);
  for (std::size_t i = 0; i < t.trial_count; ++i) {
    const auto&   c    = t.trials[i];
    const size_t* side = t.trial_sides + i * nv;
    r.trials.push_back({c.cut_size, c.groups, c.first_step, c.step_count, c.best_changed,
                        std::vector<std::size_t>(side, side + c.side_a_size),
                        std::vector<std::size_t>(side + c.side_a_size, side + nv)});
  }
  return r;
}
} // namespace datamunge::algorithms
