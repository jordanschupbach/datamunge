/// @file page_rank.cpp
/// @brief C++ wrappers over the C PageRank power loop (datamunge/algorithms/page_rank.h).
#include <datamunge/algorithms/page_rank.h>
#include <datamunge/algorithms/page_rank.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
using Edges = std::vector<std::pair<std::size_t, std::size_t>>;
/// @brief C copies of the edges.
std::vector<datamunge_algorithms_PageRankEdge> c_edges(const Edges& e) {
  std::vector<datamunge_algorithms_PageRankEdge> out;
  out.reserve(e.size());
  for (auto [u, v] : e)
    out.push_back({u, v});
  return out;
}
/// @brief C++ options to C.
datamunge_algorithms_PageRankOptions c_options(const PageRankOptions& o) {
  return {o.damping, o.tolerance, o.max_iterations, o.max_trace_entries};
}
/// @brief Scores plus C run to the C++ struct.
PageRankRun convert(std::vector<double> scores, const datamunge_algorithms_PageRankRun& c) {
  PageRankRun r;
  r.scores            = std::move(scores);
  r.iterations        = c.iterations;
  r.edge_transfers    = c.edge_transfers;
  r.dangling_checks   = c.dangling_checks;
  r.last_change       = c.last_change;
  r.contraction_bound = c.contraction_bound;
  r.converged         = c.converged;
  return r;
}
} // namespace
std::vector<double> page_rank(
    std::size_t  n,
    const Edges& edges,
    double       damping,
    double       tolerance,
    std::size_t  max_iterations) {
  return page_rank_run(n, edges, {damping, tolerance, max_iterations, 0}).scores;
}
PageRankRun page_rank_run(std::size_t n, const Edges& edges, PageRankOptions options) {
  const auto                       ce = c_edges(edges);
  datamunge_algorithms_PageRankRun r{};
  // validate before allocating the n scores, as the original did
  base::check(datamunge_algorithms_page_rank_run(n, ce.data(), ce.size(), c_options(options), nullptr, &r));
  std::vector<double> scores(n);
  base::check(datamunge_algorithms_page_rank_run(n, ce.data(), ce.size(), c_options(options), scores.data(), &r));
  return convert(std::move(scores), r);
}
PageRankTrace page_rank_trace(std::size_t n, const Edges& edges, PageRankOptions options) {
  const auto                         ce = c_edges(edges);
  datamunge_algorithms_PageRankRun   r{};
  datamunge_algorithms_PageRankTrace c{};
  {
    datamunge_algorithms_PageRankTrace probe{};
    base::check(datamunge_algorithms_page_rank_trace(n, ce.data(), ce.size(), c_options(options), nullptr, &r,
                                                     &probe));
    datamunge_algorithms_PageRankTrace_free(&probe);
  }
  std::vector<double> scores(n);
  base::check(datamunge_algorithms_page_rank_trace(n, ce.data(), ce.size(), c_options(options), scores.data(), &r,
                                                   &c));
  struct Owner {
    datamunge_algorithms_PageRankTrace* p;
    ~Owner() { datamunge_algorithms_PageRankTrace_free(p); }
  } owner{&c};
  PageRankTrace t;
  t.vertices = n;
  t.edges    = edges;
  t.options  = options;
  if (n)
    t.initial.assign(n, 1.0 / n);
  t.run = convert(n ? std::move(scores) : std::vector<double>{}, r);
  t.iterations.reserve(c.iteration_count);
  for (std::size_t k = 0; k < c.iteration_count; ++k) {
    const auto&       s = c.iterations[k];
    PageRankIteration it;
    it.ordinal        = s.ordinal;
    it.before.assign(c.before + k * n, c.before + (k + 1) * n);
    it.after.assign(c.after + k * n, c.after + (k + 1) * n);
    it.dangling_mass  = s.dangling_mass;
    it.uniform_base   = s.uniform_base;
    it.l1_change      = s.l1_change;
    it.transfer_begin = s.transfer_begin;
    it.transfer_end   = s.transfer_end;
    t.iterations.push_back(std::move(it));
  }
  t.transfers.reserve(c.transfer_count);
  for (std::size_t k = 0; k < c.transfer_count; ++k) {
    const auto& x = c.transfers[k];
    t.transfers.push_back({x.iteration, x.source, x.destination, x.out_degree, x.source_rank, x.contribution,
                           x.destination_before, x.destination_after});
  }
  t.captured_entries = c.captured_entries;
  return t;
}
Edges page_rank_demo_edges() {
  datamunge_algorithms_PageRankEdge e[3];
  datamunge_algorithms_page_rank_demo_edges(e);
  return {{e[0].source, e[0].destination}, {e[1].source, e[1].destination}, {e[2].source, e[2].destination}};
}
} // namespace datamunge::algorithms
