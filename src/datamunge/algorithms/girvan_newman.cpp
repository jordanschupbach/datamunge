/// @file girvan_newman.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/girvan_newman.h).
#include <datamunge/algorithms/girvan_newman.h>
#include <datamunge/algorithms/girvan_newman.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
namespace b = datamunge::base;
using Edges = std::vector<std::pair<std::size_t, std::size_t>>;

std::vector<datamunge_algorithms_NetworkEdge> c_edges(const Edges& edges) {
    std::vector<datamunge_algorithms_NetworkEdge> out;
    out.reserve(edges.size());
    for (const auto& [u, v] : edges) out.push_back({u, v});
    return out;
}

Edges cpp_edges(const datamunge_algorithms_NetworkEdge* edges, std::size_t count) {
    Edges out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) out.emplace_back(edges[i].first, edges[i].second);
    return out;
}

GirvanNewmanWork convert(const datamunge_algorithms_GirvanNewmanWork& w) {
    GirvanNewmanWork out;
    out.input_edges               = w.input_edges;
    out.component_passes          = w.component_passes;
    out.component_vertices        = w.component_vertices;
    out.component_neighbor_checks = w.component_neighbor_checks;
    out.rounds                    = w.rounds;
    out.source_initializations    = w.source_initializations;
    out.source_slots              = w.source_slots;
    out.bfs_pops                  = w.bfs_pops;
    out.neighbor_checks           = w.neighbor_checks;
    out.discoveries               = w.discoveries;
    out.path_updates              = w.path_updates;
    out.dependency_updates        = w.dependency_updates;
    out.edge_search_comparisons   = w.edge_search_comparisons;
    out.edge_scores               = w.edge_scores;
    out.edge_decisions            = w.edge_decisions;
    out.removed_edges             = w.removed_edges;
    return out;
}

EdgeBetweenness convert(const datamunge_algorithms_EdgeBetweenness& r) {
    EdgeBetweenness out;
    out.edges = cpp_edges(r.edges, r.edge_count);
    out.raw_scores.assign(r.raw_scores, r.raw_scores + r.edge_count);
    out.scores.assign(r.scores, r.scores + r.edge_count);
    out.work                           = convert(r.work);
    out.max_paths                      = r.max_paths;
    out.path_counts_integer_guaranteed = r.path_counts_integer_guaranteed;
    return out;
}

GirvanNewmanRun convert(const datamunge_algorithms_GirvanNewmanRun& r) {
    GirvanNewmanRun out;
    out.groups.reserve(r.group_count);
    for (std::size_t g = 0; g < r.group_count; ++g)
        out.groups.emplace_back(r.members + r.offsets[g], r.members + r.offsets[g + 1]);
    out.work                           = convert(r.work);
    out.max_paths                      = r.max_paths;
    out.path_counts_integer_guaranteed = r.path_counts_integer_guaranteed;
    return out;
}

std::vector<GirvanNewmanEvent> convert(const datamunge_algorithms_GirvanNewmanEvent* events, std::size_t count) {
    std::vector<GirvanNewmanEvent> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto&       e = events[i];
        GirvanNewmanEvent x;
        x.kind         = static_cast<GirvanNewmanEventKind>(e.kind);
        x.round        = e.round;
        x.source       = e.source;
        x.u            = e.u;
        x.v            = e.v;
        x.index        = e.index;
        x.count        = e.count;
        x.distance     = e.distance;
        x.paths_u      = e.paths_u;
        x.paths_v      = e.paths_v;
        x.dependency_v = e.dependency_v;
        x.contribution = e.contribution;
        x.dependency_u = e.dependency_u;
        x.score        = e.score;
        x.maximum      = e.maximum;
        x.accepted     = e.accepted;
        out.push_back(x);
    }
    return out;
}

NetworkGraph convert(datamunge_algorithms_NetworkGraph& g) {
    NetworkGraph out;
    try {
        out.vertex_count = g.vertex_count;
        out.edges        = cpp_edges(g.edges, g.edge_count);
    } catch (...) {
        datamunge_algorithms_NetworkGraph_free(&g);
        throw;
    }
    datamunge_algorithms_NetworkGraph_free(&g);
    return out;
}

struct BetweennessOwner {
    datamunge_algorithms_EdgeBetweenness r{};
    ~BetweennessOwner() { datamunge_algorithms_EdgeBetweenness_free(&r); }
};
struct BetweennessTraceOwner {
    datamunge_algorithms_EdgeBetweennessTrace t{};
    ~BetweennessTraceOwner() { datamunge_algorithms_EdgeBetweennessTrace_free(&t); }
};
struct RunOwner {
    datamunge_algorithms_GirvanNewmanRun r{};
    ~RunOwner() { datamunge_algorithms_GirvanNewmanRun_free(&r); }
};
struct TraceOwner {
    datamunge_algorithms_GirvanNewmanTrace t{};
    ~TraceOwner() { datamunge_algorithms_GirvanNewmanTrace_free(&t); }
};
} // namespace

EdgeBetweenness edge_betweenness(std::size_t vertex_count, const Edges& undirected_edges) {
    const auto       e = c_edges(undirected_edges);
    BetweennessOwner o;
    b::check(datamunge_algorithms_edge_betweenness(vertex_count, e.data(), e.size(), &o.r));
    return convert(o.r);
}

EdgeBetweennessTrace edge_betweenness_trace(std::size_t vertex_count, const Edges& undirected_edges,
                                            std::size_t max_records) {
    const auto            e = c_edges(undirected_edges);
    BetweennessTraceOwner o;
    b::check(datamunge_algorithms_edge_betweenness_trace(vertex_count, e.data(), e.size(), max_records, &o.t));
    EdgeBetweennessTrace out;
    out.result = convert(o.t.result);
    out.events = convert(o.t.events, o.t.event_count);
    return out;
}

std::vector<std::vector<std::size_t>> girvan_newman(std::size_t vertex_count, const Edges& undirected_edges,
                                                    std::size_t target_communities) {
    return girvan_newman_run(vertex_count, undirected_edges, target_communities).groups;
}

GirvanNewmanRun girvan_newman_run(std::size_t vertex_count, const Edges& undirected_edges,
                                  std::size_t target_communities) {
    const auto e = c_edges(undirected_edges);
    RunOwner   o;
    b::check(datamunge_algorithms_girvan_newman_run(vertex_count, e.data(), e.size(), target_communities, &o.r));
    return convert(o.r);
}

GirvanNewmanTrace girvan_newman_trace(std::size_t vertex_count, const Edges& undirected_edges,
                                      std::size_t target_communities, std::size_t max_records) {
    const auto e = c_edges(undirected_edges);
    TraceOwner o;
    b::check(datamunge_algorithms_girvan_newman_trace(vertex_count, e.data(), e.size(), target_communities,
                                                      max_records, &o.t));
    GirvanNewmanTrace out;
    out.run    = convert(o.t.run);
    out.events = convert(o.t.events, o.t.event_count);
    return out;
}

double graph_modularity(std::size_t vertex_count, const Edges& undirected_edges,
                        const std::vector<std::vector<std::size_t>>& groups) {
    const auto                      e = c_edges(undirected_edges);
    std::vector<const std::size_t*> rows;
    std::vector<std::size_t>        sizes;
    rows.reserve(groups.size());
    sizes.reserve(groups.size());
    for (const auto& g : groups) {
        rows.push_back(g.data());
        sizes.push_back(g.size());
    }
    double out = 0;
    b::check(datamunge_algorithms_graph_modularity(vertex_count, e.data(), e.size(), rows.data(), sizes.data(),
                                                   groups.size(), &out));
    return out;
}

NetworkGraph clique_bridge_graph(std::size_t left_count, std::size_t right_count, std::size_t bridges,
                                 std::size_t max_vertices) {
    datamunge_algorithms_NetworkGraph g{};
    b::check(datamunge_algorithms_clique_bridge_graph(left_count, right_count, bridges, max_vertices, &g));
    return convert(g);
}

NetworkGraph layered_graph(std::size_t layers, std::size_t width, std::size_t max_vertices) {
    datamunge_algorithms_NetworkGraph g{};
    b::check(datamunge_algorithms_layered_graph(layers, width, max_vertices, &g));
    return convert(g);
}
} // namespace datamunge::algorithms
