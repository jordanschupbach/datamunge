#pragma once
/// @file burstsort.hpp
/// @brief Byte-ordered burst-trie sorting with flat ownership, explicit work stacks and actual structure traces.

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::algorithms {

/// @brief Positive leaf capacity and optional whole-call trie-node limit.
/// A bucket bursts only when its size becomes greater than bucket_capacity.
/// max_nodes=0 means unlimited; a positive cap includes the root and throws before
/// an additional node would exceed it. Empty/singleton inputs build no trie.
/// @par Example
/// @code
/// dm::algorithms::BurstSortOptions o;o.bucket_capacity=1;
/// const auto t=dm::algorithms::burstsort_trace({"ab","aa","a",""},o);
/// std::print("{} {}\n",t.output.size(),t.output[3]); // 4 ab
/// @endcode
/// @see burstsort_with_options(), burstsort_trace()
struct BurstSortOptions {
  std::size_t bucket_capacity{8}; ///< Maximum nonburst leaf size; must be positive, default eight.
  std::size_t max_nodes{0}; ///< Complete-call node budget including root; zero for unlimited.
};

/// @brief One actual trie node, identified by its index in BurstSortTrace::nodes.
/// Root zero has parent=depth=0 and no incoming byte. Every other parent precedes
/// its child in creation order. Strings ending here precede all byte slots; their
/// original input indices retain encounter order. Compact parent links avoid
/// storing every full prefix, which could otherwise take quadratic space.
/// @par Example
/// @code
/// dm::algorithms::BurstSortOptions o;o.bucket_capacity=1;
/// const auto t=dm::algorithms::burstsort_trace({"ab","aa","a",""},o);
/// std::print("{} {}\n",t.nodes[1].depth,t.nodes[1].terminal_input_indices); // 1 [2]
/// @endcode
/// @see burstsort_prefix(), BurstSortSlot
struct BurstSortNode {
  std::size_t parent{0}; ///< Parent node id; root points to itself.
  unsigned char incoming_byte{0}; ///< Byte from parent to this node; unused at root.
  std::size_t depth{0}; ///< Number of prefix bytes consumed at this node.
  std::size_t strings{0}; ///< Final subtree string count, including terminals and all descendants.
  std::vector<std::size_t> terminal_input_indices; ///< Actual ending-string ids in encounter/output order.
};

/// @brief One occupied byte slot observed during actual ordered collection.
/// child=0 means a leaf bucket; a positive child names a real trie node (root is
/// never a child). Child slots own no bucket records. Leaf snapshots preserve
/// actual encounter order and actual sorted order; full string comparisons use
/// unsigned byte ordering, with original input id as the equality tie break.
/// Slots appear in collection preorder, with ascending byte slots within a node.
/// @par Example
/// @code
/// const auto t=dm::algorithms::burstsort_trace({"ab","aa"});
/// std::print("{} {}\n",t.slots[0].input_indices,t.slots[0].sorted_indices); // [0, 1] [1, 0]
/// @endcode
/// @see BurstSortTrace, BurstSortNode
struct BurstSortSlot {
  std::size_t node{0}; ///< Actual owning node id.
  unsigned char value{0}; ///< Routing byte, including zero as ordinary data.
  std::size_t child{0}; ///< Positive child id, or zero for a leaf bucket.
  std::size_t strings{0}; ///< Final leaf/subtree string count represented by this slot.
  std::size_t sort_comparisons{0}; ///< Actual full-string comparator calls for a leaf; zero for a child slot.
  std::vector<std::size_t> input_indices; ///< Leaf ids before sorting, empty for a child.
  std::vector<std::size_t> sorted_indices; ///< Leaf ids after sorting, empty for a child.
};

/// @brief One actual overflow and redistribution into a newly created child.
/// At creation, strings=bucket_capacity+1; later subtree sizes may be larger.
/// trigger_input_index is the item being processed, including during redistribution
/// from an earlier burst. No string values or full prefixes are copied into events.
/// @par Example
/// @code
/// dm::algorithms::BurstSortOptions o;o.bucket_capacity=1;
/// const auto t=dm::algorithms::burstsort_trace({"ab","aa"},o);
/// std::print("{} {}\n",t.bursts[0].strings,t.bursts[0].trigger_input_index); // 2 1
/// @endcode
/// @see BurstSortTrace
struct BurstSortBurst {
  std::size_t node{0}; ///< Parent owning the overflowing slot.
  unsigned char value{0}; ///< Slot byte that becomes a child edge.
  std::size_t child{0}; ///< Actual new child id in creation order.
  std::size_t child_depth{0}; ///< Newly consumed prefix length.
  std::size_t strings{0}; ///< Number of actual bucket ids redistributed at this event.
  std::size_t trigger_input_index{0}; ///< Original id being processed when overflow occurs.
};

/// @brief Owned sorted strings, stable original ids, actual bursts and final trie metadata.
/// Equal strings keep original-id order. Empty/singleton inputs take the historical
/// shortcut: nodes/slots/bursts are empty and all work counters are zero. Otherwise
/// snapshots come from the shared insertion/collection kernel, never a replay or a
/// first-byte reconstruction. Parent links represent deep prefixes without quadratic
/// prefix copies. Actual counters throw on size_t overflow. Calls share no mutable state.
/// @par Example
/// @code
/// const auto t=dm::algorithms::burstsort_trace({"b","a","a",""});
/// std::print("{}\n",t.output_input_indices); // [3, 1, 2, 0]
/// @endcode
/// @see burstsort_trace(), burstsort_prefix()
struct BurstSortTrace {
  std::vector<std::string> input; ///< Owned original strings.
  std::vector<std::string> output; ///< Sorted string copies in unsigned byte order.
  std::vector<std::size_t> output_input_indices; ///< Actual stable original-id output order.
  bool shortcut{true}; ///< Whether fewer than two strings avoided building a trie.
  std::size_t bucket_capacity{8}; ///< Capacity used for this call.
  std::vector<BurstSortNode> nodes; ///< Actual nodes in append/creation order; root is zero when present.
  std::vector<BurstSortSlot> slots; ///< Actual occupied slots in ordered collection preorder.
  std::vector<BurstSortBurst> bursts; ///< Actual chronological overflow events.
  std::size_t insertion_visits{0}; ///< Processed (node,string) work items, including redistribution and terminals.
  std::size_t byte_routes{0}; ///< Actual string-byte reads for trie routing; excludes leaf string comparisons.
  std::size_t redistributed_strings{0}; ///< Sum of bucket sizes moved into children at bursts.
  std::size_t leaf_comparisons{0}; ///< Actual comparator invocations of the C kernel's leaf merge sort (datamunge/algorithms/burstsort.h).
  std::size_t collection_slot_scans{0}; ///< Actual 256-slot directory checks over every visited trie node.
  std::size_t max_depth{0}; ///< Deepest actual node prefix, zero if root-only or shortcut.
};

/// @brief Sort strings with the original eight-item burst threshold and byte order.
/// Signature and default threshold are preserved. Empty/singleton vectors return
/// immediately. Flat node ownership and explicit insertion/collection stacks avoid
/// recursive depth in insertion, traversal and destruction. Buckets hold indices
/// into the unchanged input; full strings are copied once into output before a
/// final swap. On allocation failure the caller's vector remains unchanged. Equal
/// values retain input-id order; no collation, Unicode normalization or cache-speed
/// guarantee is implied. Ordinary calls allocate no topology/event snapshots.
/// @param a Strings to sort in unsigned byte lexicographic order, including NUL/high-bit bytes.
/// @throws std::bad_alloc If work/output storage cannot be allocated; a is unchanged.
/// @throws std::length_error If required container storage cannot fit; a is unchanged.
/// @par Example
/// @code
/// std::vector<std::string> a{"banana","apple","app",""};
/// dm::algorithms::burstsort(a);std::print("{} {}\n",a[1],a.back()); // app banana
/// @endcode
/// @par References
/// - R. Sinha and J. Zobel (2004), Cache-Conscious Sorting of Large Sets of Strings
///   with Dynamic Tries, https://people.eng.unimelb.edu.au/jzobel/fulltext/acmjea04.pdf.
///   This variant uses index buckets, dense byte directories and full-string leaf comparisons.
/// @see burstsort_with_options(), burstsort_trace()
void burstsort(std::vector<std::string>& a);

/// @brief Sort with a chosen positive bucket capacity and optional complete-call node cap.
/// Same kernel, byte order, stable identity ties and strong input preservation as
/// burstsort(). A node cap includes root; max_nodes=0 means unlimited. Exceeding a
/// positive cap throws without swapping any partially sorted data into a.
/// @param a Strings to sort, including empty strings and arbitrary byte content.
/// @param options Positive capacity and optional node limit; defaults to capacity eight, no cap.
/// @throws std::invalid_argument If capacity is zero, even for empty/singleton input.
/// @throws std::length_error If a node/container limit would be exceeded; a is unchanged.
/// @throws std::bad_alloc If work/output storage cannot be allocated; a is unchanged.
/// @par Example
/// @code
/// std::vector<std::string> a{"ab","aa","a",""};
/// dm::algorithms::BurstSortOptions o;o.bucket_capacity=1;
/// dm::algorithms::burstsort_with_options(a,o);std::print("{} {}\n",a.size(),a[3]); // 4 ab
/// @endcode
/// @par References
/// - R. Sinha and J. Zobel (2004), Cache-Conscious Sorting of Large Sets of Strings
///   with Dynamic Tries, https://people.eng.unimelb.edu.au/jzobel/fulltext/acmjea04.pdf.
/// @see burstsort(), BurstSortOptions
void burstsort_with_options(std::vector<std::string>& a,BurstSortOptions options={});

/// @brief Sort once and own actual burst events, final slot/node records and sorted input ids.
/// Uses the ordinary sort's kernel without replay or inferred first-byte counts.
/// No full prefix is stored per node; use burstsort_prefix() for selected nodes.
/// If D is input byte volume, Q node count, and n string count, algorithm storage
/// is O(D+n+256Q), with O(D+n+Q) additional owned trace storage. Routing/collection
/// work is O(D+n+256Q) plus actual full-string leaf comparisons. Long common prefixes
/// can produce deep one-child chains; the trie is not guaranteed shallow.
/// @param input Borrowed string vector, never mutated, including on failure.
/// @param options Positive capacity and optional node cap, default eight/unlimited.
/// @return Owned input/output, stable ids, actual work, events and final structure.
/// @throws std::invalid_argument If capacity is zero.
/// @throws std::length_error If a node/container limit would be exceeded.
/// @throws std::overflow_error Before an actual trace counter could wrap.
/// @throws std::bad_alloc If work/output/trace storage cannot be allocated.
/// @par Example
/// @code
/// dm::algorithms::BurstSortOptions o;o.bucket_capacity=1;
/// const auto t=dm::algorithms::burstsort_trace({"ab","aa","a",""},o);
/// std::print("{} {} {}\n",t.nodes.size(),t.bursts.size(),t.output_input_indices); // 2 1 [3, 2, 1, 0]
/// @endcode
/// @par References
/// - R. Sinha and J. Zobel (2004), Cache-Conscious Sorting of Large Sets of Strings
///   with Dynamic Tries, https://people.eng.unimelb.edu.au/jzobel/fulltext/acmjea04.pdf.
/// @see burstsort(), burstsort_prefix(), BurstSortTrace
BurstSortTrace burstsort_trace(const std::vector<std::string>& input,BurstSortOptions options={});

/// @brief Materialize one actual node prefix from compact parent links, in O(depth) work.
/// The generated trace stores no quadratic collection of full prefixes. This helper
/// checks root, strictly earlier parents and depth increments along the selected path.
/// A shortcut trace has no root. Result owns its bytes, including possible NULs.
/// @param trace Actual generated structure or a structurally compatible owned record.
/// @param node Node id in trace.nodes, with zero representing the root when present.
/// @return Owned byte prefix; empty at the root.
/// @throws std::out_of_range If node is not present, including a shortcut's missing root.
/// @throws std::invalid_argument If the selected parent/depth path or root is malformed.
/// @throws std::bad_alloc If prefix storage cannot be allocated.
/// @throws std::length_error If prefix storage cannot fit.
/// @par Example
/// @code
/// dm::algorithms::BurstSortOptions o;o.bucket_capacity=1;
/// const auto t=dm::algorithms::burstsort_trace({"ab","aa"},o);
/// std::print("{}\n",dm::algorithms::burstsort_prefix(t,1)); // a
/// @endcode
/// @see burstsort_trace(), BurstSortNode
std::string burstsort_prefix(const BurstSortTrace& trace,std::size_t node);

} // namespace datamunge::algorithms
