/// @file edmonds_karp.cpp
/// @brief C++ API over the C Edmonds-Karp kernels (datamunge/algorithms/edmonds_karp.h).
#include <datamunge/algorithms/edmonds_karp.h>
#include <datamunge/algorithms/edmonds_karp.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Edge tuple list.
using Edges=std::vector<std::tuple<std::size_t,std::size_t,double>>;
/// @brief Converts edges to C records.
/// @param edges Input edges.
/// @return C edges.
std::vector<datamunge_algorithms_FlowEdge> view(const Edges& edges) {
    std::vector<datamunge_algorithms_FlowEdge> out;out.reserve(edges.size());
    for(const auto& [u,v,c]:edges)out.push_back({u,v,c});
    return out;
}
/// @brief Converts a C result (not released).
/// @param r The C result.
/// @return The C++ result.
MaxFlowResult convert(const datamunge_algorithms_MaxFlowResult& r) {
    MaxFlowResult out;out.max_flow=r.max_flow;
    out.edge_flow.assign(r.edge_flow,r.edge_flow+r.edge_count);
    out.min_cut_source_side.assign(r.min_cut_source_side,r.min_cut_source_side+r.min_cut_size);
    return out;
}
/// @brief Converts work counts.
/// @param w The C counts.
/// @return The C++ counts.
EdmondsKarpWork convert(const datamunge_algorithms_EdmondsKarpWork& w) {
    return {w.bfs_calls,w.bfs_arc_inspections,w.augmentations,w.path_arc_updates,w.max_path_edges};
}
} // namespace
std::size_t edmonds_karp_trace_base_entries(std::size_t n,std::size_t edge_count){
    std::size_t out=0;base::check(datamunge_algorithms_edmonds_karp_trace_base_entries(n,edge_count,&out));return out;
}
EdmondsKarpResult edmonds_karp_work(std::size_t n,const Edges& edges,std::size_t source,std::size_t sink){
    const auto e=view(edges);datamunge_algorithms_MaxFlowResult r{};datamunge_algorithms_EdmondsKarpWork w{};
    base::check(datamunge_algorithms_edmonds_karp(n,e.data(),e.size(),source,sink,&r,&w));
    struct Owner{datamunge_algorithms_MaxFlowResult* p;~Owner(){datamunge_algorithms_MaxFlowResult_free(p);}} owner{&r};
    return {convert(r),convert(w)};
}
MaxFlowResult edmonds_karp(std::size_t n,const Edges& edges,std::size_t source,std::size_t sink){
    return edmonds_karp_work(n,edges,source,sink).result;
}
EdmondsKarpTrace edmonds_karp_trace(std::size_t n,const Edges& edges,std::size_t source,std::size_t sink,std::size_t max_entries){
    const auto e=view(edges);datamunge_algorithms_EdmondsKarpTrace t{};
    base::check(datamunge_algorithms_edmonds_karp_trace(n,e.data(),e.size(),source,sink,max_entries,&t));
    struct Owner{datamunge_algorithms_EdmondsKarpTrace* p;~Owner(){datamunge_algorithms_EdmondsKarpTrace_free(p);}} owner{&t};
    EdmondsKarpTrace out;out.vertex_count=t.vertex_count;out.edges=edges;out.source=t.source;out.sink=t.sink;
    out.result=convert(t.result);out.work=convert(t.work);
    out.searches.reserve(t.search_count);
    for(std::size_t i=0;i<t.search_count;++i){
        const std::size_t* l=t.search_levels?t.search_levels+i*n:nullptr;const std::size_t* p=t.search_parents?t.search_parents+i*n:nullptr;
        out.searches.push_back({std::vector<std::size_t>(l,l+(l?n:0)),std::vector<std::size_t>(p,p+(p?n:0)),t.searches[i].flow_before,t.searches[i].bfs_arc_inspections});
    }
    out.augmentations.reserve(t.augmentation_count);
    for(std::size_t i=0;i<t.augmentation_count;++i){
        const auto& a=t.augmentations[i];EdmondsKarpAugmentation x;x.search=a.search;x.amount=a.amount;x.flow_before=a.flow_before;x.flow_after=a.flow_after;
        x.path.reserve(a.path_count);
        for(std::size_t k=0;k<a.path_count;++k){const auto& q=t.path_arcs[a.path_begin+k];
            x.path.push_back({q.input_edge,q.from,q.to,q.reverse,q.residual_before,q.residual_after,q.paired_before,q.paired_after});}
        out.augmentations.push_back(std::move(x));
    }
    out.captured_entries=t.captured_entries;
    return out;
}
} // namespace datamunge::algorithms
