#pragma once
/// @file johnson_analysis.hpp
/// @brief Original Johnson fixture, bounded path controls and an actual reweighting diagram.
#include <datamunge/algorithms/johnson.hpp>
#include <datamunge/algorithms/johnson_analysis.h>
#include <datamunge/base/bridge.hpp>
#include <datamunge/plot/diagram.hpp>
#include <stdexcept>
namespace datamunge::algorithms {
/// @brief Return the original three directed edges in historical input order.
/// Owned fixed finite data, no randomness, references or shared mutation.
/// @return Edges 0->1 weight1,1->2 weight-2,0->2 weight4.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// std::print("{}\n",dm::algorithms::johnson_demo_edges().size()); // 3
/// @endcode
/// @see johnson_analyze()
inline std::vector<WeightedEdge> johnson_demo_edges() {
  std::size_t count = 0;
  const auto* e     = datamunge_algorithms_johnson_demo_edges(&count);
  std::vector<WeightedEdge> out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i)
    out.emplace_back(e[i].u, e[i].v, e[i].weight);
  return out;
}
/// @brief Generate a directed negative-unit path in ascending or reversed edge order.
/// Vertices0..n-1, edge i->i+1 weight-1; no negative cycles. Ascending order needs
/// two potential passes for n>=2; reversed order needs n passes. Both have the
/// same all-pairs answers and n(n-1)/2 Dijkstra edge checks. O(n) owned storage;
/// complete edge count admitted before allocation; n<=1 produces no edges.
/// @param n Vertex count including empty/singleton.
/// @param reversed False(default) ascending origin, true reverse input order.
/// @param max_edges Complete edge ceiling, default million, zero disables.
/// @return Owned complete edge list without RNG or shared state.
/// @throws std::length_error On enabled ceiling or vector capacity overflow.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// std::print("{}\n",dm::algorithms::johnson_analyze(4,dm::algorithms::johnson_path_edges(4,true)).work.potential_passes); // 4
/// @endcode
/// @see johnson_trace()
inline std::vector<WeightedEdge>
johnson_path_edges(std::size_t n, bool reversed = false, std::size_t max_edges = 1000000) {
  datamunge_algorithms_WeightedEdge* raw   = nullptr;
  std::size_t                        count = 0;
  base::check(datamunge_algorithms_johnson_path_edges(n, reversed, max_edges, &raw, &count));
  const base::Handle<void, datamunge_free> owned(raw);
  std::vector<WeightedEdge>                edges;
  edges.reserve(count);
  for (std::size_t i = 0; i < count; ++i)
    edges.emplace_back(raw[i].u, raw[i].v, raw[i].weight);
  return edges;
}
/// @brief Diagram one actual reweight event from the producing trace, without solver replay.
/// Shows original endpoints/weight, terminal h values and recorded reduced weight.
/// Checks local identity/finite shape only, not provenance of caller-edited histories.
/// Constant primitive count, no caller mutation or retained references.
/// @param trace Borrowed same-execution trace with a completed reweight phase.
/// @param edge Original edge index, default0.
/// @return Owned fitted four-node native concept diagram.
/// @throws std::out_of_range If the original edge is absent.
/// @throws std::invalid_argument On absent reweight event, bad endpoint/potential shape or nonfinite shown values.
/// @throws std::bad_alloc On graphics allocation failure.
/// @par Example
/// @code
/// const auto t=dm::algorithms::johnson_trace(3,dm::algorithms::johnson_demo_edges());
/// std::print("{}\n",dm::algorithms::johnson_reweight_diagram(t,1).to_svg().empty()); // false
/// @endcode
/// @see JohnsonEvent, johnson_trace()
graphics::Diagram johnson_reweight_diagram(const JohnsonTrace& trace, std::size_t edge = 0);
} // namespace datamunge::algorithms
