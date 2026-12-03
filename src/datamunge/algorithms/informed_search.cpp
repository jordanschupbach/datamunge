/// @file informed_search.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/informed_search.h).
#include <datamunge/algorithms/informed_search.h>
#include <datamunge/algorithms/informed_search.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
using CEdge = datamunge_algorithms_InformedSearchEdge;

std::vector<CEdge> c_edges(const std::vector<std::tuple<std::size_t,std::size_t,double>>& edges) {
  std::vector<CEdge> out;
  out.reserve(edges.size());
  for (const auto& [u,v,w] : edges) out.push_back({u,v,w});
  return out;
}

InformedSearchResult take(datamunge_algorithms_InformedSearchResult& c) {
  InformedSearchResult r;
  r.cost = c.cost;
  r.path.assign(c.path, c.path + c.path_size);
  r.expanded = c.expanded;
  r.found = c.found != 0;
  datamunge_algorithms_InformedSearchResult_free(&c);
  return r;
}
} // namespace

InformedSearchResult a_star_search(std::size_t n,
    const std::vector<std::tuple<std::size_t,std::size_t,double>>& edges,
    std::size_t start, std::size_t goal, const std::vector<double>& heuristic) {
  const auto e = c_edges(edges);
  datamunge_algorithms_InformedSearchResult c{};
  base::check(datamunge_algorithms_a_star_search(n,e.data(),e.size(),start,goal,heuristic.data(),heuristic.size(),&c));
  return take(c);
}

InformedSearchResult b_star_search(std::size_t n,
    const std::vector<std::tuple<std::size_t,std::size_t,double>>& edges,
    std::size_t start, const std::vector<std::size_t>& goals, const std::vector<double>& h) {
  const auto e = c_edges(edges);
  datamunge_algorithms_InformedSearchResult c{};
  base::check(datamunge_algorithms_b_star_search(n,e.data(),e.size(),start,goals.data(),goals.size(),h.data(),h.size(),&c));
  return take(c);
}

InformedSearchTrace b_star_search_trace(std::size_t n,
    const std::vector<std::tuple<std::size_t,std::size_t,double>>& edges,
    std::size_t start, const std::vector<std::size_t>& goals, const std::vector<double>& h) {
  const auto e = c_edges(edges);
  datamunge_algorithms_InformedSearchTrace c{};
  base::check(datamunge_algorithms_b_star_search_trace(n,e.data(),e.size(),start,goals.data(),goals.size(),h.data(),
                                                       h.size(),&c));
  InformedSearchTrace trace;
  trace.expansions.reserve(c.expansion_count);
  for (std::size_t k = 0; k < c.expansion_count; ++k) {
    const auto& x = c.expansions[k];
    trace.expansions.push_back({x.vertex,x.path_cost,x.priority,x.queued});
  }
  trace.result = take(c.result);
  datamunge_algorithms_InformedSearchTrace_free(&c);
  return trace;
}
} // namespace datamunge::algorithms
