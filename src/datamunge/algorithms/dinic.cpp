/// @file dinic.cpp
/// @brief C++ API over the C Dinic maximum flow (datamunge/algorithms/dinic.h).
#include <datamunge/algorithms/dinic.h>
#include <datamunge/algorithms/dinic.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Copies C++ capacity tuples into C edges.
/// @param edges The edges.
/// @return C copies.
std::vector<datamunge_algorithms_FlowEdge> to_c(const std::vector<CapacityEdge>& edges){
    std::vector<datamunge_algorithms_FlowEdge> c;c.reserve(edges.size());
    for(const auto& [u,v,w]:edges)c.push_back({u,v,w});
    return c;
}
/// @brief Converts a C result (not released here).
/// @param r The result.
/// @return The C++ result.
MaxFlowResult result_of(const datamunge_algorithms_MaxFlowResult& r){
    MaxFlowResult o;o.max_flow=r.max_flow;
    o.edge_flow.assign(r.edge_flow,r.edge_flow+r.edge_count);
    o.min_cut_source_side.assign(r.min_cut_source_side,r.min_cut_source_side+r.min_cut_size);
    return o;
}
/// @brief Converts a C network (not released here).
/// @param g The network.
/// @return The C++ network.
FlowNetwork network_of(const datamunge_algorithms_FlowNetwork& g){
    FlowNetwork o{g.vertex_count,{},g.source,g.sink};o.edges.reserve(g.edge_count);
    for(std::size_t i=0;i<g.edge_count;++i)o.edges.emplace_back(g.edges[i].from,g.edges[i].to,g.edges[i].capacity);
    return o;
}
/// @brief Owns a C network.
struct NetworkGuard{datamunge_algorithms_FlowNetwork* p; ///< The network.
    ~NetworkGuard(){datamunge_algorithms_FlowNetwork_free(p);}};
} // namespace
MaxFlowResult dinic_max_flow(std::size_t vertex_count,const std::vector<CapacityEdge>& edges,std::size_t source,std::size_t sink){
    const auto c=to_c(edges);datamunge_algorithms_MaxFlowResult r{};
    base::check(datamunge_algorithms_dinic_max_flow(vertex_count,c.data(),c.size(),source,sink,&r));
    struct Guard{datamunge_algorithms_MaxFlowResult* p;~Guard(){datamunge_algorithms_MaxFlowResult_free(p);}}guard{&r};
    return result_of(r);
}
DinicTrace dinic_max_flow_trace(std::size_t vertex_count,const std::vector<CapacityEdge>& edges,std::size_t source,std::size_t sink,std::size_t max_trace_entries){
    const auto c=to_c(edges);datamunge_algorithms_DinicTrace t{};
    base::check(datamunge_algorithms_dinic_max_flow_trace(vertex_count,c.data(),c.size(),source,sink,max_trace_entries,&t));
    struct Guard{datamunge_algorithms_DinicTrace* p;~Guard(){datamunge_algorithms_DinicTrace_free(p);}}guard{&t};
    DinicTrace trace;
    trace.network={vertex_count,edges,source,sink};
    trace.result=result_of(t.result);
    const auto& w=t.work;
    trace.work={w.bfs_calls,w.blocking_phases,w.bfs_arc_inspections,w.dfs_arc_inspections,w.current_arc_advances,w.augmentations,w.path_arc_updates,w.max_path_edges};
    const std::size_t n=t.network.vertex_count;
    trace.phases.reserve(t.phase_count);
    for(std::size_t i=0;i<t.phase_count;++i){const auto& p=t.phases[i];
        trace.phases.push_back({std::vector<std::size_t>(t.levels+i*n,t.levels+(i+1)*n),p.sink_level,p.augmentation_begin,p.augmentation_count,
            p.flow_before,p.flow_after,p.bfs_arc_inspections,p.dfs_arc_inspections,p.current_arc_advances});}
    trace.augmentations.reserve(t.augmentation_count);
    for(std::size_t i=0;i<t.augmentation_count;++i){const auto& a=t.augmentations[i];
        DinicAugmentation event{a.phase,a.amount,a.flow_before,a.flow_after,{}};event.path.reserve(a.path_count);
        for(std::size_t k=0;k<a.path_count;++k){const auto& x=t.path_arcs[a.path_begin+k];
            event.path.push_back({x.input_edge,x.from,x.to,x.reverse,x.residual_before,x.residual_after,x.paired_before,x.paired_after});}
        trace.augmentations.push_back(std::move(event));}
    return trace;
}
FlowCertificate max_flow_certificate(std::size_t vertex_count,const std::vector<CapacityEdge>& edges,std::size_t source,std::size_t sink,const MaxFlowResult& result,double tolerance){
    const auto c=to_c(edges);datamunge_algorithms_FlowCertificate fc{};
    base::check(datamunge_algorithms_max_flow_certificate(vertex_count,c.data(),c.size(),source,sink,result.max_flow,result.edge_flow.data(),
        result.edge_flow.size(),result.min_cut_source_side.data(),result.min_cut_source_side.size(),tolerance,&fc));
    struct Guard{datamunge_algorithms_FlowCertificate* p;~Guard(){datamunge_algorithms_FlowCertificate_free(p);}}guard{&fc};
    FlowCertificate o{fc.cut_capacity,fc.max_capacity_violation,fc.max_conservation_error,fc.source_net_flow,fc.sink_net_flow,
        fc.value_balance_error,fc.duality_gap,fc.cut_separates,fc.feasible,fc.optimal_within_tolerance,
        std::vector<std::size_t>(fc.crossing_edges,fc.crossing_edges+fc.crossing_count)};
    return o;
}
FlowNetwork dinic_disjoint_paths(std::size_t paths,std::size_t length,double capacity,std::size_t max_edges){
    datamunge_algorithms_FlowNetwork g{};
    base::check(datamunge_algorithms_dinic_disjoint_paths(paths,length,capacity,max_edges,&g));
    NetworkGuard guard{&g};return network_of(g);
}
FlowNetwork dinic_staircase_paths(std::size_t paths,std::size_t max_edges){
    datamunge_algorithms_FlowNetwork g{};
    base::check(datamunge_algorithms_dinic_staircase_paths(paths,max_edges,&g));
    NetworkGuard guard{&g};return network_of(g);
}
} // namespace datamunge::algorithms
