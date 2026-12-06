#pragma once
/// @file graph_coloring_analysis.hpp
/// @brief Checked tiny graph families, crown witnesses and native coloring diagrams.
#include <algorithm>
#include <cmath>
#include <datamunge/algorithms/graph_coloring.hpp>
#include <datamunge/plot/diagram.hpp>
#include <format>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>

namespace datamunge::algorithms {
/// @brief Owned undirected graph fixture with explicit vertex count, including isolates.
/// Edges retain their order and may be edited; family builders produce simple
/// loopless graphs. No coloring or optimality certificate is implied by storage.
/// @par Example
/// @code
/// const auto g=dm::algorithms::coloring_cycle(5);
/// std::print("{} {}\n",g.vertices,g.edges.size()); // 5 5
/// @endcode
/// @see coloring_cycle(), coloring_complete(), coloring_crown()
struct ColoringGraph {
  std::size_t vertices{0}; ///< Complete vertex count, including isolates.
  std::vector<std::pair<std::size_t, std::size_t>> edges; ///< Owned undirected edge records.
};
/// @brief Checked geometry for report family builders.
namespace coloring_analysis_detail {
/// @brief Checked size product for complete family generation.
/// @param a First nonnegative count.
/// @param b Second nonnegative count.
/// @return Exact size_t product.
/// @throws std::length_error On overflow.
std::size_t product(std::size_t a, std::size_t b);
/// @brief Enforce a known complete edge count before allocation.
/// @param count Required whole records.
/// @param cap Optional complete edge cap; zero disables it.
/// @throws std::length_error On policy or container limit.
void edges(std::size_t count, std::size_t cap);
} // namespace coloring_analysis_detail
/// @brief Generate the simple cycle 0–1–...–(n−1)–0.
/// No randomness or input references. O(n) output/work. n must be at least three.
/// @param n Cycle size.
/// @param max_edges Complete known edge cap, default one million; zero disables it.
/// @return Owned n-vertex/n-edge fixture.
/// @throws std::invalid_argument If n<3.
/// @throws std::length_error On complete edge cap/container limit.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// std::print("{}\n",dm::algorithms::coloring_cycle(5).edges.size()); // 5
/// @endcode
/// @see coloring_complete()
ColoringGraph coloring_cycle(std::size_t n, std::size_t max_edges = 1000000);
/// @brief Generate each unordered edge of the complete loopless graph once.
/// Computes n(n−1)/2 without overflowing an intermediate when the result fits.
/// Empty/singleton graphs have no edges. O(n²) output/work for n>=2.
/// @param n Vertex count.
/// @param max_edges Complete known edge cap, default one million; zero disables it.
/// @return Owned complete graph in lexicographic edge order.
/// @throws std::length_error On size overflow, complete edge cap or container limit.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// std::print("{}\n",dm::algorithms::coloring_complete(4).edges.size()); // 6
/// @endcode
/// @see coloring_cycle()
ColoringGraph coloring_complete(std::size_t n, std::size_t max_edges = 1000000);
/// @brief Generate K(k,k) minus its matched pairs, in paired or grouped vertex numbering.
/// Paired IDs are a_i=2i,b_i=2i+1; grouped IDs a_i=i,b_i=k+i.
/// All degrees are k−1. For k>=2 the graph has an edge and is bipartite, hence
/// chromatic number two. Paired ID ties make this native greedy use k colors;
/// grouped ID ties use two. The underlying abstract graphs are isomorphic.
/// O(k²) output/work, no random state or caller references.
/// @param k Number of matched pairs, at least two.
/// @param paired Interleave pair IDs if true (default), group sides if false.
/// @param max_edges Complete k(k−1) edge cap, default one million; zero disables it.
/// @return Owned 2k-vertex simple crown fixture.
/// @throws std::invalid_argument If k<2.
/// @throws std::length_error On size overflow, edge cap or container limit.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto g=dm::algorithms::coloring_crown(4);
/// std::print("{}\n",dm::algorithms::greedy_coloring(g.vertices,g.edges).num_colors); // 4
/// @endcode
/// @see coloring_crown_witness()
ColoringGraph
coloring_crown(std::size_t k, bool paired = true, std::size_t max_edges = 1000000);
/// @brief Return the explicit two-color bipartition for a generated crown numbering.
/// This is a constructive feasible witness, not a general exact-coloring solver.
/// Labels own their storage; both colors occur for every permitted k.
/// @param k Pair count, at least two.
/// @param paired Same numbering choice as coloring_crown(), default true.
/// @return Owned 2k labels with every a-side zero and b-side one; num_colors=2.
/// @throws std::invalid_argument If k<2.
/// @throws std::length_error On 2k overflow/container limit.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto c=dm::algorithms::coloring_crown_witness(3);
/// std::print("{} {}\n",c.color[0],c.color[1]); // 0 1
/// @endcode
/// @see coloring_crown()
ColoringResult coloring_crown_witness(std::size_t k, bool paired = true);
/// @brief Draw a small supplied coloring on an equal-scale circular native graph diagram.
/// Validates endpoints and label vector length; loops are omitted to match the
/// library projection. Parallel records are drawn separately on coincident links.
/// Does not certify properness or optimality. Node labels include vertex ID and
/// actual color number, so palette reuse cannot hide distinct numeric labels.
/// O(n+edges) retained geometry plus diagram node-lookup costs. Empty input gives
/// a text-only diagram; at most 32 vertices are permitted for legibility.
/// @param graph Borrowed graph, never mutated or retained.
/// @param coloring Borrowed labels, one per vertex; arbitrary size_t labels allowed.
/// @param title Owned display title, default generic.
/// @return Owned editable native diagram with actual supplied labels.
/// @throws std::invalid_argument On endpoints, label length, more than 32 vertices,
/// or diagram geometry rejected after unusually wide labels expand adjacent nodes.
/// @throws std::bad_alloc On allocation failure.
/// @throws std::length_error On diagram/string/container limits.
/// @par Example
/// @code
/// const auto g=dm::algorithms::coloring_cycle(5);
/// dm::algorithms::coloring_diagram(g,dm::algorithms::greedy_coloring(g.vertices,g.edges)).save_svg("build/coloring.svg");
/// @endcode
/// @see greedy_coloring_trace()
graphics::Diagram coloring_diagram(
    const ColoringGraph&  graph,
    const ColoringResult& coloring,
    std::string           title = "Actual supplied graph coloring");
} // namespace datamunge::algorithms
