/// @file k_medoids.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/k_medoids.h).
#include <datamunge/algorithms/k_medoids.h>
#include <datamunge/algorithms/k_medoids.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
struct Rows {
  std::vector<const double*> pointers;
  std::vector<std::size_t>   sizes;
  explicit Rows(const std::vector<std::vector<double>>& v) {
    pointers.reserve(v.size());
    sizes.reserve(v.size());
    for (const auto& row : v) {
      pointers.push_back(row.data());
      sizes.push_back(row.size());
    }
  }
};
KMedoidsResult take(const datamunge_algorithms_KMedoidsResult& c) {
  KMedoidsResult r;
  r.medoids.assign(c.medoids, c.medoids + c.k);
  r.assignment.assign(c.assignment, c.assignment + c.n);
  r.total_cost = c.total_cost;
  r.iterations = c.iterations;
  return r;
}
} // namespace
KMedoidsResult k_medoids(
    const std::vector<std::vector<double>>& data,
    std::size_t                             k,
    std::size_t                             max_iterations,
    std::uint64_t                           seed) {
  const Rows rows(data);
  datamunge_algorithms_KMedoidsResult c{};
  base::check(datamunge_algorithms_k_medoids(rows.pointers.data(), rows.sizes.data(), data.size(), k, max_iterations,
                                             seed, &c));
  base::Handle<datamunge_algorithms_KMedoidsResult, datamunge_algorithms_KMedoidsResult_free> owned(&c);
  return take(c);
}
KMedoidsTrace k_medoids_trace(
    const std::vector<std::vector<double>>& data,
    std::size_t                             k,
    std::size_t                             max_iterations,
    std::uint64_t                           seed,
    std::size_t                             max_entries,
    std::size_t                             max_distance_cells) {
  const Rows rows(data);
  datamunge_algorithms_KMedoidsTrace c{};
  base::check(datamunge_algorithms_k_medoids_trace(rows.pointers.data(), rows.sizes.data(), data.size(), k,
                                                   max_iterations, seed, max_entries, max_distance_cells, &c));
  base::Handle<datamunge_algorithms_KMedoidsTrace, datamunge_algorithms_KMedoidsTrace_free> owned(&c);
  KMedoidsTrace out;
  out.data                   = data;
  out.result                 = take(c.result);
  out.work.distance_pairs    = c.work.distance_pairs;
  out.work.assignment_passes = c.work.assignment_passes;
  out.work.candidates        = c.work.candidates;
  out.work.distance_lookups  = c.work.distance_lookups;
  out.stop                   = static_cast<KMedoidsStop>(c.stop);
  out.candidates.reserve(c.candidate_count);
  for (std::size_t i = 0; i < c.candidate_count; ++i) {
    const auto& x = c.candidates[i];
    out.candidates.push_back({x.iteration, x.slot, x.point, x.cost, x.best_changed != 0});
  }
  const std::size_t kk = c.result.k, n = c.result.n;
  out.states.reserve(c.state_count);
  for (std::size_t s = 0; s < c.state_count; ++s)
    out.states.push_back({std::vector<std::size_t>(c.state_medoids + s * kk, c.state_medoids + (s + 1) * kk),
                          std::vector<std::size_t>(c.state_assignments + s * n, c.state_assignments + (s + 1) * n),
                          c.state_costs[s]});
  out.captured_entries = c.captured_entries;
  return out;
}
} // namespace datamunge::algorithms
