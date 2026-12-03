#pragma once
/// @file bron_kerbosch.hpp
/// @brief Deterministic maximal-clique enumeration, actual pivot frames and multipartite fixtures.
#include <datamunge/algorithms/bron_kerbosch.h>
#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace datamunge::algorithms {
/// @brief One owned actual recursion-entry frame of pivoted Bron-Kerbosch.
/// r is the current clique in search insertion order. Disjoint p/x contain
/// vertices adjacent to every member of r: p may still branch, x was processed
/// earlier at this frame's ancestors/siblings. They are not lists of already
/// reported vertices. Each frame is captured before its own branch loop mutates
/// p/x. Returned clique members are sorted separately, without changing records.
/// @par Example
/// @code
/// const auto trace=dm::algorithms::bron_kerbosch_trace(3,{{1,2},{0,2},{0,1}});
/// std::print("{} {}\n",trace.nodes[0].pivot,trace.nodes[0].branch_vertices); // 0 [0]
/// @endcode
/// @see BronKerboschTrace, bron_kerbosch_trace()
struct BronKerboschNode {
    std::size_t id{0}; ///< Preorder frame index, matching its index in the owning trace.
    std::size_t parent{0}; ///< Parent frame index; the root (id zero) uses parent zero.
    int via_vertex{-1}; ///< Candidate selected by the parent, or -1 for the root.
    std::vector<int> r; ///< Current clique in actual insertion order.
    std::vector<int> p; ///< Candidate set at frame entry, in deterministic inherited order.
    std::vector<int> x; ///< Excluded set at frame entry, in actual inherited/appended order.
    int pivot{-1}; ///< Actual pivot from p then x, or -1 when both sets are empty.
    int pivot_degree{0}; ///< Number of the pivot's neighbours in this frame's p.
    std::vector<int> branch_vertices; ///< Actual snapshot p minus N(pivot), in p order.
    bool reported{false}; ///< Both p and x are empty; this frame emits a maximal clique.
};

/// @brief Owned maximal cliques, actual frames, histogram and logical search counters.
/// Clique members are sorted; outer order is deterministic depth-first discovery
/// order, preserving the historical implementation. The empty zero-vertex graph
/// emits one empty clique. Counts describe this library's vector/matrix search,
/// not wall time or a general optimal-time guarantee. Nodes add O((n+1)*C) retained
/// vertex storage for C calls; ordinary enumeration allocates no diagnostic records.
/// @par Example
/// @code
/// const auto trace=dm::algorithms::bron_kerbosch_trace(3,{{1},{0,2},{1}});
/// std::print("{} {}\n",trace.cliques.size(),trace.clique_size_counts[2]); // 2 2
/// @endcode
/// @see bron_kerbosch_trace(), BronKerboschNode
struct BronKerboschTrace {
    std::vector<std::vector<int>> cliques; ///< Owned maximal cliques with sorted members and discovery outer order.
    std::vector<BronKerboschNode> nodes; ///< Actual preorder frames, copied before their branch loops.
    std::vector<std::size_t> clique_size_counts; ///< Counts indexed by size 0..n, including the empty-graph size-zero clique.
    int vertex_count{0}; ///< Validated n; only the first n adjacency rows are used.
    std::size_t edge_count{0}; ///< Unique undirected non-loop edges after union symmetrisation.
    std::size_t input_adjacency_entries{0}; ///< Original entries in the first n rows, including duplicates and loops.
    std::size_t recursive_calls{0}; ///< Actual frame entries, including reported and non-reporting leaves.
    std::size_t branches{0}; ///< Actual parent-to-child calls, equal to recursive_calls-1 on success.
    std::size_t pivot_candidates{0}; ///< Vertices examined in all p-union-x pivot selections.
    std::size_t pivot_tests{0}; ///< Matrix adjacency probes during pivot scoring.
    std::size_t branch_tests{0}; ///< Matrix probes forming p minus N(pivot) branch snapshots.
    std::size_t intersection_tests{0}; ///< Matrix probes while forming child p/x intersections.
    std::size_t max_depth{0}; ///< Greatest actual r size, with root depth zero.
};

/// @brief Private conversions between C++ adjacency/results and the C search.
namespace bron_kerbosch_detail {
/// @brief Owns a C trace until it has been copied.
struct Owner {
    datamunge_algorithms_BronKerboschTrace t{}; ///< The C trace.
    ~Owner() {datamunge_algorithms_BronKerboschTrace_free(&t);}
};

/// @brief Flatten the rows the C search reads (the first min(rows,max(n,0))) into CSR form.
/// @param n Requested vertex count.
/// @param adjacency Borrowed adjacency rows.
/// @param offsets Receives row offsets (rows+1 entries).
/// @param entries Receives the concatenated rows.
/// @return Number of rows passed to C; fewer than n only when too few rows were supplied.
inline std::size_t flatten(int n,const std::vector<std::vector<int>>& adjacency,
                           std::vector<std::size_t>& offsets,std::vector<int>& entries) {
    const std::size_t rows=std::min(adjacency.size(),static_cast<std::size_t>(std::max(n,0)));
    offsets.assign(1,0);offsets.reserve(rows+1);
    for (std::size_t u=0;u<rows;++u) {
        entries.insert(entries.end(),adjacency[u].begin(),adjacency[u].end());
        offsets.push_back(entries.size());
    }
    return rows;
}

/// @brief Copy the C cliques.
/// @param t C trace.
/// @return Owned cliques in discovery order.
inline std::vector<std::vector<int>> cliques(const datamunge_algorithms_BronKerboschTrace& t) {
    std::vector<std::vector<int>> out;out.reserve(t.clique_count);
    for (std::size_t k=0;k<t.clique_count;++k)
        out.emplace_back(t.clique_members+t.clique_offsets[k],t.clique_members+t.clique_offsets[k+1]);
    return out;
}
} // namespace bron_kerbosch_detail

/// @brief Enumerate every inclusion-maximal clique of a union-symmetrised integer graph.
/// Preserves the original inline signature, sorted clique members and discovery
/// outer order. This is not just one largest clique. Uses vertices 0..n-1;
/// each used adjacency entry adds an undirected edge, duplicates collapse and
/// valid self-loops are ignored. Extra rows are ignored, preserving legacy input
/// semantics. The empty graph returns one empty clique. Inputs are borrowed only
/// during the call and never changed; outputs own their storage. Pivot scoring
/// scans p then x and keeps the first maximum; branches follow p order.
/// With A used input entries, C actual calls and S returned vertex ids plus
/// clique headers, conservative work is O(A+(n+1)^2*(C+1)+S*log(n+2)); storage is
/// O(n^2+S), including the matrix and value-copied recursion sets. Ordinary calls
/// retain no diagnostic records. Output and search can grow exponentially.
/// @param n Nonnegative number of vertices.
/// @param adjacency At least n rows with endpoints in [0,n); later rows are ignored.
/// @return Owned maximal cliques, including singleton isolates and the n=0 empty clique.
/// @throws std::invalid_argument If n is negative or fewer than n rows are supplied.
/// @throws std::out_of_range If an endpoint in a used row is invalid.
/// @throws std::overflow_error Before logical counter wrap; allocation failures propagate.
/// @par Example
/// @code
/// std::print("{}\n",dm::algorithms::bron_kerbosch(3,{{1},{0,2},{1}})); // [[0, 1], [1, 2]]
/// @endcode
/// @par References
/// - C. Bron and J. Kerbosch (1973), Algorithm 457: finding all cliques of an
///   undirected graph, CACM 16(9), 575-577, doi:10.1145/362342.362367.
///   This vector/matrix implementation uses maximum-neighbours-in-p pivoting.
/// @see bron_kerbosch_trace(), complete_multipartite_graph()
inline std::vector<std::vector<int>> bron_kerbosch(int n,const std::vector<std::vector<int>>& adjacency) {
    std::vector<std::size_t> offsets;std::vector<int> entries;
    const auto rows=bron_kerbosch_detail::flatten(n,adjacency,offsets,entries);
    bron_kerbosch_detail::Owner owner;
    base::check(datamunge_algorithms_bron_kerbosch(n,offsets.data(),entries.data(),rows,&owner.t));
    return bron_kerbosch_detail::cliques(owner.t);
}

/// @brief Record actual recursion-entry sets, pivot branches and maximal-clique counts.
/// Uses exactly the same kernel and output ordering as bron_kerbosch(). Snapshots
/// precede each frame's branch loop; parent p/x must be updated by preceding sibling
/// choices before deriving a later child. Records keep r in search insertion order.
/// Adds O((n+1)*C) retained set/branch storage and O(n) histogram storage. A positive
/// max_calls throws before entering an excess frame, returning no partial result;
/// zero (default) is unlimited. This limit does not avoid adjacency-matrix allocation.
/// Input validation, symmetrisation and ownership rules match ordinary enumeration.
/// @param n Nonnegative vertex count.
/// @param adjacency At least n rows with valid used endpoints; extra rows ignored.
/// @param max_calls Maximum complete-search frame entries, or zero for unlimited.
/// @return Owned cliques, actual preorder frames, histogram and logical counts.
/// @throws std::invalid_argument If n or the row count is invalid.
/// @throws std::out_of_range If a used endpoint is invalid.
/// @throws std::runtime_error If a positive call limit is exhausted; no partial result returned.
/// @throws std::overflow_error Before counter wrap; allocation failures propagate.
/// @par Example
/// @code
/// const auto trace=dm::algorithms::bron_kerbosch_trace(3,{{1,2},{0,2},{0,1}});
/// std::print("{} {}\n",trace.recursive_calls,trace.max_depth); // 4 3
/// @endcode
/// @par References
/// - C. Bron and J. Kerbosch (1973), doi:10.1145/362342.362367; actual shared
///   pivoted search records, not a separately reconstructed recursion tree.
/// @see bron_kerbosch(), BronKerboschNode, BronKerboschTrace
inline BronKerboschTrace bron_kerbosch_trace(int n,const std::vector<std::vector<int>>& adjacency,std::size_t max_calls=0) {
    std::vector<std::size_t> offsets;std::vector<int> entries;
    const auto rows=bron_kerbosch_detail::flatten(n,adjacency,offsets,entries);
    bron_kerbosch_detail::Owner owner;
    base::check(datamunge_algorithms_bron_kerbosch_trace(n,offsets.data(),entries.data(),rows,max_calls,&owner.t));
    const auto& t=owner.t;
    BronKerboschTrace trace;
    trace.cliques=bron_kerbosch_detail::cliques(t);
    trace.nodes.reserve(t.node_count);
    for (std::size_t i=0;i<t.node_count;++i) {
        const auto& c=t.nodes[i];
        trace.nodes.push_back({c.id,c.parent,c.via_vertex,std::vector<int>(c.r,c.r+c.r_count),
            std::vector<int>(c.p,c.p+c.p_count),std::vector<int>(c.x,c.x+c.x_count),c.pivot,c.pivot_degree,
            std::vector<int>(c.branch_vertices,c.branch_vertices+c.branch_count),c.reported});
    }
    trace.clique_size_counts.assign(t.clique_size_counts,t.clique_size_counts+t.clique_size_count_count);
    trace.vertex_count=t.vertex_count;trace.edge_count=t.edge_count;
    trace.input_adjacency_entries=t.input_adjacency_entries;trace.recursive_calls=t.recursive_calls;
    trace.branches=t.branches;trace.pivot_candidates=t.pivot_candidates;trace.pivot_tests=t.pivot_tests;
    trace.branch_tests=t.branch_tests;trace.intersection_tests=t.intersection_tests;trace.max_depth=t.max_depth;
    return trace;
}

/// @brief Build a complete multipartite undirected graph with consecutive vertex groups.
/// Every pair in different parts is adjacent; vertices in one part are not.
/// Positive part sizes produce symmetric, sorted, duplicate-free rows. An empty
/// list returns zero rows. For n total vertices, O(n^2) work and O(n+E) owned
/// output/temporary storage, without randomness, borrowed results or shared mutation.
/// @param part_sizes Positive sizes of consecutive parts; an empty list is allowed.
/// @return Owned adjacency lists, with vertices labelled consecutively from zero.
/// @throws std::invalid_argument If any part is nonpositive.
/// @throws std::overflow_error If the total vertex count exceeds int, before allocation.
/// Allocation/capacity failures propagate for large valid output.
/// @par Example
/// @code
/// const auto adjacency=dm::algorithms::complete_multipartite_graph({2,2});
/// std::print("{}\n",adjacency[0]); // [2, 3]
/// @endcode
/// @see bron_kerbosch_trace()
inline std::vector<std::vector<int>> complete_multipartite_graph(const std::vector<int>& part_sizes) {
    std::size_t* offsets=nullptr;int* entries=nullptr;int n=0;
    base::check(datamunge_algorithms_complete_multipartite_graph(part_sizes.data(),part_sizes.size(),&offsets,&entries,&n));
    base::CBuffer<std::size_t> owned_offsets(offsets);base::CBuffer<int> owned_entries(entries);
    std::vector<std::vector<int>> adjacency(static_cast<std::size_t>(n));
    for (int u=0;u<n;++u) adjacency[u].assign(entries+offsets[u],entries+offsets[u+1]);
    return adjacency;
}
} // namespace datamunge::algorithms
