/// @file gabow_scc.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/gabow_scc.h).
#include <datamunge/algorithms/gabow_scc.h>
#include <datamunge/algorithms/gabow_scc.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
namespace b = datamunge::base;

/// @brief Borrowed row view of a C++ adjacency.
struct Rows {
    std::vector<const int*>  rows;
    std::vector<std::size_t> widths;
    explicit Rows(const SccAdjacency& adj) {
        rows.reserve(adj.size());
        widths.reserve(adj.size());
        for (const auto& r : adj) {
            rows.push_back(r.data());
            widths.push_back(r.size());
        }
    }
    datamunge_algorithms_SccAdjacency c() const { return {rows.data(), widths.data(), rows.size()}; }
};

GabowWork convert(const datamunge_algorithms_GabowWork& w) {
    GabowWork o;
    o.visited_vertices   = w.visited_vertices;
    o.edges_examined     = w.edges_examined;
    o.tree_edges         = w.tree_edges;
    o.open_edges         = w.open_edges;
    o.closed_edges       = w.closed_edges;
    o.root_pushes        = w.root_pushes;
    o.root_pops          = w.root_pops;
    o.root_collapses     = w.root_collapses;
    o.component_closures = w.component_closures;
    o.assignments        = w.assignments;
    o.dfs_pushes         = w.dfs_pushes;
    o.dfs_pops           = w.dfs_pops;
    o.open_pushes        = w.open_pushes;
    o.open_pops          = w.open_pops;
    o.peak_dfs           = w.peak_dfs;
    o.peak_open          = w.peak_open;
    o.peak_roots         = w.peak_roots;
    o.event_count        = w.event_count;
    return o;
}

struct ResultOwner {
    datamunge_algorithms_GabowResult r{};
    ~ResultOwner() { datamunge_algorithms_GabowResult_free(&r); }
};
struct TraceOwner {
    datamunge_algorithms_GabowTrace t{};
    ~TraceOwner() { datamunge_algorithms_GabowTrace_free(&t); }
};
struct SummaryOwner {
    datamunge_algorithms_SccSummary s{};
    ~SummaryOwner() { datamunge_algorithms_SccSummary_free(&s); }
};
} // namespace

std::vector<int> gabow_scc(int n, const SccAdjacency& adj) { return gabow_scc_work(n, adj).components; }

GabowResult gabow_scc_work(int n, const SccAdjacency& adj) {
    const Rows  v(adj);
    ResultOwner o;
    b::check(datamunge_algorithms_gabow_scc_work(n, v.c(), &o.r));
    GabowResult out;
    out.components.assign(o.r.components, o.r.components + o.r.n);
    out.work = convert(o.r.work);
    return out;
}

std::size_t gabow_scc_trace_entries(int n, std::size_t edges) {
    std::size_t out = 0;
    b::check(datamunge_algorithms_gabow_scc_trace_entries(n, edges, &out));
    return out;
}

GabowTrace gabow_scc_trace(int n, const SccAdjacency& adj, std::size_t max_entries) {
    const Rows v(adj);
    TraceOwner o;
    b::check(datamunge_algorithms_gabow_scc_trace(n, v.c(), max_entries, &o.t));
    const auto& t = o.t;
    const auto  N = t.result.n;
    GabowTrace  out;
    out.components.assign(t.result.components, t.result.components + N);
    out.work = convert(t.result.work);
    out.adjacency.reserve(N);
    for (std::size_t u = 0; u < N; ++u)
        out.adjacency.emplace_back(t.adjacency + t.adjacency_offsets[u], t.adjacency + t.adjacency_offsets[u + 1]);
    out.events.reserve(t.event_count);
    for (std::size_t i = 0; i < t.event_count; ++i) {
        const auto& e = t.events[i];
        GabowEvent  g;
        g.kind    = datamunge_algorithms_gabow_event_kind_name(e.kind);
        g.u       = e.u;
        g.v       = e.v;
        g.counter = e.counter;
        g.ncomp   = e.ncomp;
        g.comp.assign(e.comp, e.comp + N);
        g.preorder.assign(e.preorder, e.preorder + N);
        g.path.assign(e.path, e.path + e.path_count);
        g.roots.assign(e.roots, e.roots + e.root_count);
        g.stack.reserve(e.stack_count);
        for (std::size_t k = 0; k < e.stack_count; ++k) g.stack.emplace_back(e.stack[k].vertex, e.stack[k].next);
        out.events.push_back(std::move(g));
    }
    out.captured_entries = t.captured_entries;
    return out;
}

bool scc_same_partition(const std::vector<int>& a, const std::vector<int>& c) {
    bool out = false;
    b::check(datamunge_algorithms_scc_same_partition(a.data(), a.size(), c.data(), c.size(), &out));
    return out;
}

SccSummary scc_summary(const SccAdjacency& adj, const std::vector<int>& components) {
    const Rows   v(adj);
    SummaryOwner o;
    b::check(datamunge_algorithms_scc_summary(v.c(), components.data(), components.size(), &o.s));
    const auto& s = o.s;
    SccSummary  out;
    out.groups.reserve(s.group_count);
    out.adjacency.reserve(s.group_count);
    for (std::size_t k = 0; k < s.group_count; ++k) {
        out.groups.push_back({s.labels[k], std::vector<int>(s.group_vertices + s.group_offsets[k],
                                                            s.group_vertices + s.group_offsets[k + 1])});
        out.adjacency.emplace_back(s.adjacency + s.adjacency_offsets[k], s.adjacency + s.adjacency_offsets[k + 1]);
    }
    out.internal_edges      = s.internal_edges;
    out.cross_edges         = s.cross_edges;
    out.unique_cross_edges  = s.unique_cross_edges;
    out.reverse_topological = s.reverse_topological;
    return out;
}

SccAdjacency gabow_scc_example_graph() {
    std::size_t widths[DATAMUNGE_ALGORITHMS_GABOW_EXAMPLE_VERTICES];
    int         neighbors[DATAMUNGE_ALGORITHMS_GABOW_EXAMPLE_EDGES];
    datamunge_algorithms_gabow_scc_example_graph(widths, neighbors);
    SccAdjacency out;
    std::size_t  at = 0;
    for (const auto w : widths) {
        out.emplace_back(neighbors + at, neighbors + at + w);
        at += w;
    }
    return out;
}
} // namespace datamunge::algorithms
