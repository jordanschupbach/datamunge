/// @file kruskal.cpp
/// @brief C++ wrapper over the C Kruskal execution (kruskal.h).
#include <datamunge/algorithms/kruskal.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
static_assert(sizeof(KruskalStep) == sizeof(datamunge_algorithms_KruskalStep),
              "KruskalStep layout must match the C record (step container limit uses its size)");
/// @brief Copies C++ edge tuples into C edges.
std::vector<datamunge_algorithms_WeightedEdge> to_c(const std::vector<WeightedEdge>& edges) {
    std::vector<datamunge_algorithms_WeightedEdge> ce;
    ce.reserve(edges.size());
    for (const auto& [u, v, w] : edges) ce.push_back({u, v, w});
    return ce;
}
/// @brief Converts a C outcome (not released here).
KruskalOutcome convert(const datamunge_algorithms_KruskalOutcome& c) {
    KruskalOutcome o;
    o.result.edges.reserve(c.result.edge_count);
    for (std::size_t i = 0; i < c.result.edge_count; ++i)
        o.result.edges.emplace_back(c.result.edges[i].u, c.result.edges[i].v, c.result.edges[i].weight);
    o.result.total_weight = c.result.total_weight;
    o.result.is_connected = c.result.is_connected;
    o.work = {c.work.input_edges, c.work.scanned_edges, c.work.accepted_edges, c.work.cycle_rejections,
              c.work.find_calls};
    return o;
}
} // namespace
KruskalOutcome kruskal_work(std::size_t n,const std::vector<WeightedEdge>& edges){
    const auto ce = to_c(edges);
    datamunge_algorithms_KruskalOutcome c{};
    base::check(datamunge_algorithms_kruskal_work(n, ce.data(), ce.size(), &c));
    struct Guard { datamunge_algorithms_KruskalOutcome* p; ~Guard() { datamunge_algorithms_KruskalOutcome_free(p); } } guard{&c};
    return convert(c);
}
MinimumSpanningTree kruskal(std::size_t n,const std::vector<WeightedEdge>& edges){return kruskal_work(n,edges).result;}
KruskalTrace kruskal_trace(std::size_t n,const std::vector<WeightedEdge>& edges,std::size_t max_entries){
    const auto ce = to_c(edges);
    datamunge_algorithms_KruskalTrace c{};
    base::check(datamunge_algorithms_kruskal_trace(n, ce.data(), ce.size(), max_entries, &c));
    struct Guard { datamunge_algorithms_KruskalTrace* p; ~Guard() { datamunge_algorithms_KruskalTrace_free(p); } } guard{&c};
    KruskalTrace t;
    t.input_edges = edges;
    t.steps.reserve(c.step_count);
    for (std::size_t i = 0; i < c.step_count; ++i) {
        const auto& s = c.steps[i];
        t.steps.push_back({s.input_index, s.root_u, s.root_v, s.accepted, s.components_after});
    }
    t.outcome = convert(c.outcome);
    t.captured_entries = c.captured_entries;
    return t;
}
} // namespace datamunge::algorithms
