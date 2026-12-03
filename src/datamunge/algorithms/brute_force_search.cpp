/// @file brute_force_search.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/brute_force_search.h).
#include <datamunge/algorithms/brute_force_search.h>
#include <datamunge/algorithms/brute_force_search.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
/// @brief Helpers for brute_force_search.cpp.
namespace {
/// @brief Interleaved (u, v) copy of an edge list.
/// @param edges Borrowed endpoint pairs.
/// @return Owned flat copy.
std::vector<std::size_t> flat(const std::vector<std::pair<std::size_t,std::size_t>>& edges) {
    std::vector<std::size_t> out;out.reserve(2*edges.size());
    for (const auto& [u,v]:edges) out.push_back(u),out.push_back(v);
    return out;
}
/// @brief Copy of a C array (empty for a null pointer).
/// @param p Borrowed C array.
/// @param n Element count.
/// @return Owned vector.
std::vector<std::size_t> copy(const std::size_t* p,std::size_t n) {
    return n?std::vector<std::size_t>(p,p+n):std::vector<std::size_t>{};
}
/// @brief Converts a C path result.
/// @param c Borrowed C result.
/// @return Owned C++ result.
BasicPathResult convert(const datamunge_algorithms_BasicPathResult& c) {
    BasicPathResult r;r.path=copy(c.path,c.path_size);r.expanded=c.expanded;r.found=c.found;
    return r;
}
} // namespace
BasicPathResult brute_force_search(std::size_t n,const std::vector<std::pair<std::size_t,std::size_t>>& edges,
                                   std::size_t start,std::size_t goal) {
    const auto e=flat(edges);
    struct Owner {
        datamunge_algorithms_BasicPathResult c{};
        ~Owner() {datamunge_algorithms_BasicPathResult_free(&c);}
    } owner;
    base::check(datamunge_algorithms_brute_force_search(n,e.data(),edges.size(),start,goal,&owner.c));
    return convert(owner.c);
}
BruteForceTrace brute_force_search_trace(std::size_t n,const std::vector<std::pair<std::size_t,std::size_t>>& edges,
                                         std::size_t start,std::size_t goal,BruteForceTraceOptions options) {
    const auto e=flat(edges);
    struct Owner {
        datamunge_algorithms_BruteForceTrace c{};
        ~Owner() {datamunge_algorithms_BruteForceTrace_free(&c);}
    } owner;
    base::check(datamunge_algorithms_brute_force_search_trace(n,e.data(),edges.size(),start,goal,
                                                              {options.max_visits,options.record_paths},&owner.c));
    const auto& c=owner.c;
    BruteForceTrace out;
    out.result=convert(c.result);
    out.steps.reserve(c.step_count);
    for (std::size_t i=0;i<c.step_count;++i) {
        const auto& s=c.steps[i];
        out.steps.push_back({s.id,s.parent,s.vertex,s.depth,copy(c.path_values+s.path_offset,s.path_size),
                             s.incumbent_vertices_before,s.incumbent_vertices_after,s.edges_examined,
                             s.cycle_rejections,s.goal,s.improved,s.pruned});
    }
    out.edges_examined=c.edges_examined;out.cycle_rejections=c.cycle_rejections;out.bound_prunes=c.bound_prunes;
    out.goal_visits=c.goal_visits;out.improvements=c.improvements;out.max_depth=c.max_depth;
    out.paths_recorded=c.paths_recorded;
    return out;
}
std::vector<std::pair<std::size_t,std::size_t>> complete_directed_graph_edges(std::size_t n) {
    std::size_t* raw=nullptr;std::size_t count=0;
    base::check(datamunge_algorithms_complete_directed_graph_edges(n,&raw,&count));
    base::CBuffer<std::size_t> owned(raw);
    std::vector<std::pair<std::size_t,std::size_t>> edges;edges.reserve(count);
    for (std::size_t k=0;k<count;++k) edges.emplace_back(raw[2*k],raw[2*k+1]);
    return edges;
}
} // namespace datamunge::algorithms
