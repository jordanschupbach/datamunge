/// @file bidirectional_search.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/bidirectional_search.h).

#include <datamunge/algorithms/bidirectional_search.h>
#include <datamunge/algorithms/bidirectional_search.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {

/// @brief Helpers for bidirectional_search.cpp.
namespace {

/// Interleaved (u, v) copy of an edge list.
std::vector<std::size_t> flat(const std::vector<std::pair<std::size_t, std::size_t>>& edges) {
    std::vector<std::size_t> out;
    out.reserve(2 * edges.size());
    for (const auto& [u, v] : edges) out.push_back(u), out.push_back(v);
    return out;
}

/// C copy of a weighted edge list.
std::vector<datamunge_algorithms_PairSearchEdge> flat(
    const std::vector<std::tuple<std::size_t, std::size_t, double>>& edges) {
    std::vector<datamunge_algorithms_PairSearchEdge> out;
    out.reserve(edges.size());
    for (const auto& [u, v, w] : edges) out.push_back({u, v, w});
    return out;
}

/// Runs a C search and converts (and releases) its result.
template <class Fn> PairSearchResult convert(Fn&& fn) {
    struct Owner {
        datamunge_algorithms_PairSearchResult c{};
        ~Owner() { datamunge_algorithms_PairSearchResult_free(&c); }
    } owner;
    base::check(fn(&owner.c));
    const auto&      c = owner.c;
    PairSearchResult r;
    if (c.path_size) r.path.assign(c.path, c.path + c.path_size);
    r.found             = c.found;
    r.distance          = c.distance;
    r.forward_expanded  = c.forward_expanded;
    r.backward_expanded = c.backward_expanded;
    r.edges_scanned     = c.edges_scanned;
    r.meeting_vertex    = c.meeting_vertex;
    return r;
}

} // namespace

PairSearchResult bfs_pair_search(std::size_t n, const std::vector<std::pair<std::size_t, std::size_t>>& edges,
                                 std::size_t start, std::size_t goal, bool directed) {
    const auto e = flat(edges);
    return convert([&](datamunge_algorithms_PairSearchResult* out) {
        return datamunge_algorithms_bfs_pair_search(n, e.data(), edges.size(), start, goal, directed, out);
    });
}

PairSearchResult bidirectional_bfs(std::size_t n, const std::vector<std::pair<std::size_t, std::size_t>>& edges,
                                   std::size_t start, std::size_t goal, bool directed) {
    const auto e = flat(edges);
    return convert([&](datamunge_algorithms_PairSearchResult* out) {
        return datamunge_algorithms_bidirectional_bfs(n, e.data(), edges.size(), start, goal, directed, out);
    });
}

PairSearchResult dijkstra_pair_search(std::size_t n, const std::vector<std::tuple<std::size_t, std::size_t, double>>& edges,
                                      std::size_t start, std::size_t goal) {
    const auto e = flat(edges);
    return convert([&](datamunge_algorithms_PairSearchResult* out) {
        return datamunge_algorithms_dijkstra_pair_search(n, e.data(), e.size(), start, goal, out);
    });
}

PairSearchResult bidirectional_dijkstra(std::size_t n, const std::vector<std::tuple<std::size_t, std::size_t, double>>& edges,
                                        std::size_t start, std::size_t goal) {
    const auto e = flat(edges);
    return convert([&](datamunge_algorithms_PairSearchResult* out) {
        return datamunge_algorithms_bidirectional_dijkstra(n, e.data(), e.size(), start, goal, out);
    });
}

std::vector<std::size_t> ball_sizes(std::size_t n, const std::vector<std::pair<std::size_t, std::size_t>>& edges,
                                    std::size_t source, std::size_t max_radius, bool directed) {
    const auto               e = flat(edges);
    std::vector<std::size_t> counts(max_radius + 1, 0);
    base::check(datamunge_algorithms_ball_sizes(n, e.data(), edges.size(), source, max_radius, directed, counts.data()));
    return counts;
}

} // namespace datamunge::algorithms
