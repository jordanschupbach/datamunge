/// @file trust_rank.cpp
/// @brief C++ wrapper over the C TrustRank power iteration (trust_rank.h).
#include <datamunge/algorithms/trust_rank.h>
#include <datamunge/algorithms/trust_rank.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
/// @brief Implement the checked canonical trust_rank_work producer; contracts are declared in the matching header.
TrustRankWork trust_rank_work(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    const std::vector<std::size_t>&                         seeds,
    double                                                  damping,
    double                                                  tolerance,
    std::size_t                                             max_iterations,
    std::size_t                                             max_records) {
  std::vector<std::size_t> flat;
  flat.reserve(edges.size() * 2);
  for (auto [u, v] : edges) {
    flat.push_back(u);
    flat.push_back(v);
  }
  datamunge_algorithms_TrustRankWork c{};
  base::check(datamunge_algorithms_trust_rank_work(
      n, flat.data(), edges.size(), seeds.data(), seeds.size(), damping, tolerance, max_iterations,
      max_records, &c));
  struct Free {
    datamunge_algorithms_TrustRankWork* p;
    ~Free() { datamunge_algorithms_TrustRankWork_free(p); }
  } guard{&c};
  TrustRankWork r;
  r.rank.assign(c.rank, c.rank + c.n);
  r.teleport.assign(c.teleport, c.teleport + c.n);
  r.iterates.reserve(c.iterate_count);
  for (std::size_t i = 0; i < c.iterate_count; ++i)
    r.iterates.emplace_back(c.iterates + i * c.n, c.iterates + (i + 1) * c.n);
  r.deltas.assign(c.deltas, c.deltas + c.iterations);
  r.iterations  = c.iterations;
  r.edge_visits = c.edge_visits;
  r.converged   = c.converged != 0;
  return r;
}
} // namespace datamunge::algorithms
