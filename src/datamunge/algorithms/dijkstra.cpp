/// @file dijkstra.cpp
/// @brief C++ wrapper over the C lazy-heap Dijkstra (dijkstra.h).
#include <datamunge/algorithms/dijkstra.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
using Edge = std::tuple<std::size_t,std::size_t,double>;
/// @brief Copies C++ edge tuples into C edges.
std::vector<datamunge_algorithms_WeightedEdge> to_c(const std::vector<Edge>& edges) {
    std::vector<datamunge_algorithms_WeightedEdge> ce;
    ce.reserve(edges.size());
    for (const auto& [u, v, w] : edges) ce.push_back({u, v, w});
    return ce;
}
/// @brief Converts a C result.
ShortestPathResult convert(const datamunge_algorithms_ShortestPathResult& c) {
    ShortestPathResult r;
    r.distance.assign(c.distance, c.distance + c.n);
    r.predecessor.assign(c.predecessor, c.predecessor + c.n);
    return r;
}
} // namespace
ShortestPathResult dijkstra(std::size_t n,const std::vector<Edge>& edges,std::size_t source){
    const auto ce = to_c(edges);
    datamunge_algorithms_ShortestPathResult c{};
    base::check(datamunge_algorithms_dijkstra(n, ce.data(), ce.size(), source, &c));
    struct Guard { datamunge_algorithms_ShortestPathResult* p; ~Guard() { datamunge_algorithms_ShortestPathResult_free(p); } } guard{&c};
    return convert(c);
}
DijkstraTrace dijkstra_trace(std::size_t n,const std::vector<Edge>& edges,std::size_t source,std::size_t max_events){
    const auto ce = to_c(edges);
    datamunge_algorithms_DijkstraTrace c{};
    base::check(datamunge_algorithms_dijkstra_trace(n, ce.data(), ce.size(), source, max_events, &c));
    struct Guard { datamunge_algorithms_DijkstraTrace* p; ~Guard() { datamunge_algorithms_DijkstraTrace_free(p); } } guard{&c};
    DijkstraTrace t;
    t.source = c.source;
    t.result = convert(c.result);
    const auto& w = c.work;
    t.work = {w.input_edges, w.edges_examined, w.successful_relaxations, w.heap_pushes,
              w.heap_pops, w.stale_pops, w.settled_vertices, w.max_heap_size};
    t.predecessor_edge.assign(c.predecessor_edge, c.predecessor_edge + c.result.n);
    if (c.settled_count) t.settled_order.assign(c.settled_order, c.settled_order + c.settled_count);
    t.pops.reserve(c.pop_count);
    for (std::size_t i = 0; i < c.pop_count; ++i) {
        const auto& p = c.pops[i];
        t.pops.push_back({p.vertex, p.key, p.live_distance, p.stale, p.heap_before, p.heap_after,
                          p.relaxation_begin, p.relaxation_count});
    }
    t.relaxations.reserve(c.relaxation_count);
    for (std::size_t i = 0; i < c.relaxation_count; ++i) {
        const auto& x = c.relaxations[i];
        t.relaxations.push_back({x.edge_index, x.from, x.to, x.weight, x.from_distance, x.distance_before,
                                 x.candidate, x.predecessor_before, x.improved, x.heap_after});
    }
    return t;
}
std::vector<std::size_t> reconstruct_path(const ShortestPathResult& result,std::size_t target){
    std::size_t* p = nullptr;
    std::size_t size = 0;
    base::check(datamunge_algorithms_dijkstra_reconstruct_path(result.distance.data(), result.distance.size(),
                                                               result.predecessor.data(), result.predecessor.size(),
                                                               target, &p, &size));
    base::CBuffer<std::size_t> hold(p);
    return std::vector<std::size_t>(p, p + size);
}
std::vector<Edge> dijkstra_parallel_workload(std::size_t count,std::size_t max_edges){
    datamunge_algorithms_WeightedEdge* c = nullptr;
    base::check(datamunge_algorithms_dijkstra_parallel_workload(count, max_edges, &c));
    base::CBuffer<datamunge_algorithms_WeightedEdge> hold(c);
    std::vector<Edge> result;
    result.reserve(count);
    for (std::size_t i = 0; i < count; ++i) result.emplace_back(c[i].u, c[i].v, c[i].weight);
    return result;
}
} // namespace datamunge::algorithms
