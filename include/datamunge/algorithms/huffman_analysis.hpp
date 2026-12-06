#pragma once
/// @file huffman_analysis.hpp
/// @brief Native Huffman fixture, numerical summaries and bounded actual-tree diagrams.
#include <algorithm>
#include <cmath>
#include <datamunge/algorithms/huffman_coding.hpp>
#include <datamunge/plot/diagram.hpp>
#include <datamunge/plot/plot.hpp>
#include <limits>
#include <set>
#include <stdexcept>
namespace datamunge::algorithms {
/// @brief Return the original two-sentence89-byte source, including its joining space.
/// Owned ASCII bytes, no external data, shared state or retained references.
/// @return Original fixed text with all26 letters, spaces and periods.
/// @throws std::bad_alloc On string allocation failure.
/// @par Example
/// @code
/// std::print("{}\n",dm::algorithms::huffman_example_text().size()); // 89
/// @endcode
/// @see huffman_build_trace()
std::string huffman_example_text();
/// @brief Computed entropy, weighted mean and Kraft diagnostics for supplied counts/lengths.
/// Values use long-double accumulation then double conversion, not exact
/// certificates or proof of optimality/prefix validity. Empty support gives zeros.
/// @par Example
/// @code
/// const dm::algorithms::HuffmanSummary s;std::print("{}\n",s.active_symbols); // 0
/// @endcode
struct HuffmanSummary {
  std::size_t active_symbols{0}; ///< Actual positive-count symbols.
  double entropy_bits{0}; ///< Computed empirical -sum p*log2(p), zero for empty/singleton support.
  double mean_bits{0};    ///< Computed sum p*length, singleton positive convention yields1.
  double kraft_sum{0};    ///< Computed sum2^-length over positive symbols; can round/underflow.
};
/// @brief Summarize complete positive-count lengths without rerunning construction.
/// Requires equal dimensions, zero length exactly for zero count and positive
/// lengths for positive counts. Does not assert those lengths form a prefix
/// code or are optimal. Supports every uint64 input through finite long-double
/// totals; O(K) work, O(1) storage, no mutation/retained references. Numerical
/// diagnostics can round, especially highly unbalanced or very deep inputs.
/// @param counts Borrowed complete original-index uint64 counts.
/// @param lengths Borrowed corresponding positive/absent lengths.
/// @return Computed support/entropy/weighted mean/Kraft diagnostics.
/// @throws std::invalid_argument On dimension or support/length-domain mismatch.
/// @par Example
/// @code
/// const auto s=dm::algorithms::huffman_summary({1,1},{1,1});
/// std::print("{} {}\n",s.entropy_bits,s.mean_bits); // 1 1
/// @endcode
/// @see huffman_counts_trace(), HuffmanSummary
HuffmanSummary huffman_summary(
    const std::vector<std::uint64_t>& counts,
    const std::vector<int>&           lengths);
/// @brief Draw actual producing count-tree topology and exact-weight labels in a native diagram.
/// Checks dimensions/basic nodes, admits the actual complete leaf count before
/// layout allocation, then verifies connectivity/unique positive leaves/depths
/// and merge/topology agreement. It does not independently prove heap minimality
/// for manually modified trace data. Labels longer than12 digits are abbreviated;
/// full exact weights remain in records. Empty support gets a labelled empty node.
/// O(K+nodes) checking/layout work beyond decimal-label lengths, O(nodes) owned
/// layout/render storage. Leaf x positions follow actual left-to-right DFS order;
/// each parent is centred between its children, with y from actual depth.
/// @param trace Borrowed actual complete count trace, never mutated or retained.
/// @param max_leaves Complete displayed leaf cap, default16; zero disables policy.
/// @return Owned native Diagram; editable report code chooses the output file.
/// @throws std::invalid_argument On malformed shape/topology/merge/length metadata.
/// @throws std::length_error On complete display quota or index/count limits.
/// @throws std::bad_alloc On layout/diagram allocation failure.
/// @par Example
/// @code
/// const auto t=dm::algorithms::huffman_counts_trace({5,2,1});
/// const auto d=dm::algorithms::huffman_tree_diagram(t);
/// std::print("{}\n",t.merges.size()); // 2
/// @endcode
/// @see graphics::Diagram, huffman_counts_trace()
graphics::Diagram huffman_tree_diagram(
    const HuffmanCountsTrace& trace,
    std::size_t               max_leaves = 16);
} // namespace datamunge::algorithms
