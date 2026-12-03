/// @file bellman_ford.cpp
/// @brief C++ wrapper over the C Bellman-Ford implementations (bellman_ford.h).

#include <datamunge/algorithms/bellman_ford.hpp>

#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {

namespace {

using Edges = std::vector<std::tuple<std::size_t, std::size_t, double>>;

/// @brief Copies C++ edge tuples into C edges.
std::vector<datamunge_algorithms_WeightedEdge> to_c(const Edges& edges) {
    std::vector<datamunge_algorithms_WeightedEdge> ce;
    ce.reserve(edges.size());
    for (const auto& [u, v, w] : edges) ce.push_back({u, v, w});
    return ce;
}

/// @brief Converts (and releases) a C result.
BellmanFordResult convert(datamunge_algorithms_BellmanFordResult& c) {
    struct Guard {
        datamunge_algorithms_BellmanFordResult* p;
        ~Guard() { datamunge_algorithms_BellmanFordResult_free(p); }
    } guard{&c};
    BellmanFordResult r;
    r.distance.assign(c.distance, c.distance + c.n);
    r.predecessor.assign(c.predecessor, c.predecessor + c.n);
    r.has_negative_cycle = c.has_negative_cycle;
    if (c.negative_cycle_size) r.negative_cycle.assign(c.negative_cycle, c.negative_cycle + c.negative_cycle_size);
    r.passes = c.passes;
    if (c.passes) r.relaxations_per_pass.assign(c.relaxations_per_pass, c.relaxations_per_pass + c.passes);
    r.edge_checks = c.edge_checks;
    return r;
}

}  // namespace

BellmanFordResult bellman_ford(std::size_t n, const Edges& edges, std::size_t source) {
    const auto ce = to_c(edges);
    datamunge_algorithms_BellmanFordResult c{};
    base::check(datamunge_algorithms_bellman_ford(n, ce.data(), ce.size(), source, &c));
    return convert(c);
}

BellmanFordResult bellman_ford_queue(std::size_t n, const Edges& edges, std::size_t source) {
    const auto ce = to_c(edges);
    datamunge_algorithms_BellmanFordResult c{};
    base::check(datamunge_algorithms_bellman_ford_queue(n, ce.data(), ce.size(), source, &c));
    return convert(c);
}

std::vector<std::size_t> shortest_path_to(const BellmanFordResult& result, std::size_t target) {
    std::size_t* p = nullptr;
    std::size_t  size = 0;
    base::check(datamunge_algorithms_bellman_ford_path_to(result.distance.data(), result.predecessor.data(),
                                                          result.distance.size(), target, &p, &size));
    base::CBuffer<std::size_t> hold(p);
    return std::vector<std::size_t>(p, p + size);
}

} // namespace datamunge::algorithms
