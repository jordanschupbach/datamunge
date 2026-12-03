/// @file backtracking.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/backtracking.h).

#include <datamunge/algorithms/backtracking.h>
#include <datamunge/algorithms/backtracking.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {

using Edges = std::vector<std::pair<std::size_t, std::size_t>>;

Edges take_edges(std::size_t* data, std::size_t count) {
    base::CBuffer<std::size_t> owned(data);
    Edges                      e;
    e.reserve(count);
    for (std::size_t k = 0; k < count; ++k) e.emplace_back(data[2 * k], data[2 * k + 1]);
    return e;
}

std::vector<std::size_t> flatten(const Edges& edges) {
    std::vector<std::size_t> flat;
    flat.reserve(2 * edges.size());
    for (auto [u, v] : edges) {
        flat.push_back(u);
        flat.push_back(v);
    }
    return flat;
}

}  // namespace

std::vector<std::pair<std::size_t, std::size_t>> grid_graph_edges(std::size_t rows, std::size_t cols) {
    std::size_t* e = nullptr;
    std::size_t  n = 0;
    base::check(datamunge_algorithms_grid_graph_edges(rows, cols, &e, &n));
    return take_edges(e, n);
}

std::vector<std::pair<std::size_t, std::size_t>> knight_graph_edges(std::size_t rows, std::size_t cols) {
    std::size_t* e = nullptr;
    std::size_t  n = 0;
    base::check(datamunge_algorithms_knight_graph_edges(rows, cols, &e, &n));
    return take_edges(e, n);
}

std::vector<std::pair<std::size_t, std::size_t>> complete_graph_edges(std::size_t n) {
    std::size_t* e = nullptr;
    std::size_t  m = 0;
    base::check(datamunge_algorithms_complete_graph_edges(n, &e, &m));
    return take_edges(e, m);
}

SimplePathCount count_simple_paths(std::size_t n, const std::vector<std::pair<std::size_t, std::size_t>>& edges,
                                   std::size_t start, std::size_t goal, bool directed, std::uint64_t node_limit) {
    const auto                           flat = flatten(edges);
    datamunge_algorithms_SimplePathCount c{};
    base::check(datamunge_algorithms_count_simple_paths(n, flat.data(), edges.size(), start, goal, directed, node_limit,
                                                        &c));
    return {c.paths, c.nodes, c.dead_ends, c.max_depth};
}

HamiltonianSearch hamiltonian_path(std::size_t n, const std::vector<std::pair<std::size_t, std::size_t>>& edges,
                                   std::size_t start, BranchOrder order, bool prune, std::uint64_t node_limit) {
    const auto flat = flatten(edges);
    struct Owner {
        datamunge_algorithms_HamiltonianSearch c{};
        ~Owner() { datamunge_algorithms_HamiltonianSearch_free(&c); }
    } owner;
    const auto c_order = order == BranchOrder::FewestOnward ? DATAMUNGE_ALGORITHMS_BRANCH_ORDER_FEWEST_ONWARD
                                                            : DATAMUNGE_ALGORITHMS_BRANCH_ORDER_INDEX;
    base::check(datamunge_algorithms_hamiltonian_path(n, flat.data(), edges.size(), start, c_order, prune, node_limit,
                                                      &owner.c));
    const auto&       c = owner.c;
    HamiltonianSearch out;
    out.found      = c.found;
    out.hit_limit  = c.hit_limit;
    out.path.assign(c.path, c.path + c.path_size);
    out.nodes      = c.nodes;
    out.backtracks = c.backtracks;
    out.pruned     = c.pruned;
    return out;
}

}  // namespace datamunge::algorithms
