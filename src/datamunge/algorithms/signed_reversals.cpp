/// @file signed_reversals.cpp
/// @brief C++ wrappers over the C validated reversal BFS (signed_reversals.h).
#include <datamunge/algorithms/signed_reversals.h>
#include <datamunge/algorithms/signed_reversals.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical checked native producers and owned algorithm values.
namespace datamunge::algorithms {
namespace {
/// @brief Run the C search and convert the owned result.
SignedReversalRun run(const std::vector<int>& start, const SignedReversalOptions& o, bool capture) {
  datamunge_algorithms_SignedReversalRun c{};
  base::check(datamunge_algorithms_signed_reversal_run(
      start.data(), start.size(), {o.max_genes, o.max_states, o.max_edges}, capture ? 1 : 0, &c));
  struct Free {
    datamunge_algorithms_SignedReversalRun* r;
    ~Free() { datamunge_algorithms_SignedReversalRun_free(r); }
  } guard{&c};
  SignedReversalRun r;
  r.result.distance = c.distance;
  r.result.reversals.reserve(c.reversals_size);
  for (std::size_t i = 0; i < c.reversals_size; ++i)
    r.result.reversals.emplace_back(c.reversals[i].first, c.reversals[i].last);
  r.states    = c.states;
  r.generated = c.generated;
  r.path.reserve(c.path_size);
  for (std::size_t k = 0; k < c.path_size; ++k) {
    const int* p = c.path_permutations + k * c.genes;
    r.path.push_back({std::vector<int>(p, p + c.genes), c.path[k].breakpoints,
                      {c.path[k].reversal.first, c.path[k].reversal.last}});
  }
  r.layers.reserve(c.layers_size);
  for (std::size_t i = 0; i < c.layers_size; ++i)
    r.layers.push_back({c.layers[i].depth, c.layers[i].expanded, c.layers[i].generated, c.layers[i].discovered});
  return r;
}
} // namespace
SignedReversalRun signed_reversal_run(const std::vector<int>& s, const SignedReversalOptions& o) {
  return run(s, o, false);
}
SignedReversalRun signed_reversal_trace(const std::vector<int>& s, const SignedReversalOptions& o) {
  return run(s, o, true);
}
SignedReversalResult sort_by_reversals(const std::vector<int>& s) {
  return signed_reversal_run(s).result;
}
int signed_breakpoints(const std::vector<int>& p) {
  int out = 0;
  base::check(datamunge_algorithms_signed_breakpoints(p.data(), p.size(), &out));
  return out;
}
std::vector<int> signed_apply_reversal(std::vector<int> p, int i, int j) {
  base::check(datamunge_algorithms_signed_apply_reversal(p.data(), p.size(), i, j));
  return p;
}
} // namespace datamunge::algorithms
