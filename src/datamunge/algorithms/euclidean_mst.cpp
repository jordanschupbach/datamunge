/// @file euclidean_mst.cpp
/// @brief C++ API over the C Euclidean MST (datamunge/algorithms/euclidean_mst.h).
#include <datamunge/algorithms/euclidean_mst.h>
#include <datamunge/algorithms/euclidean_mst.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Copies the input points into C points.
/// @param points The points.
/// @return C copies.
std::vector<datamunge_algorithms_Point2D> to_c(const std::vector<Point2D>& points){
    std::vector<datamunge_algorithms_Point2D> c;c.reserve(points.size());
    for(const auto& p:points)c.push_back({p.x,p.y});
    return c;
}
/// @brief Converts C edges.
/// @param e Edges.
/// @param n Count.
/// @return Edge tuples.
std::vector<WeightedEdge> edges_of(const datamunge_algorithms_WeightedEdge* e,std::size_t n){
    std::vector<WeightedEdge> r;r.reserve(n);
    for(std::size_t i=0;i<n;++i)r.emplace_back(e[i].u,e[i].v,e[i].weight);
    return r;
}
/// @brief Converts a C tree.
/// @param t The tree.
/// @return The C++ tree.
MinimumSpanningTree tree_of(const datamunge_algorithms_MinimumSpanningTree& t){
    MinimumSpanningTree r;r.edges=edges_of(t.edges,t.edge_count);r.total_weight=t.total_weight;r.is_connected=t.is_connected;
    return r;
}
/// @brief Converts C Kruskal counters.
/// @param w The counters.
/// @return The C++ counters.
KruskalWork work_of(const datamunge_algorithms_KruskalWork& w){
    return {w.input_edges,w.scanned_edges,w.accepted_edges,w.cycle_rejections,w.find_calls};
}
} // namespace
std::size_t euclidean_mst_pair_count(std::size_t point_count){
    std::size_t out=0;
    base::check(datamunge_algorithms_euclidean_mst_pair_count(point_count,&out));
    return out;
}
EuclideanMstOutcome euclidean_minimum_spanning_tree_work(const std::vector<Point2D>& points){
    const auto c=to_c(points);
    datamunge_algorithms_EuclideanMstOutcome o{};
    base::check(datamunge_algorithms_euclidean_minimum_spanning_tree_work(c.data(),c.size(),&o));
    struct Guard{datamunge_algorithms_EuclideanMstOutcome* p;~Guard(){datamunge_algorithms_EuclideanMstOutcome_free(p);}}guard{&o};
    return {tree_of(o.result),{o.work.distance_evaluations,work_of(o.work.kruskal)}};
}
MinimumSpanningTree euclidean_minimum_spanning_tree(const std::vector<Point2D>& points){return euclidean_minimum_spanning_tree_work(points).result;}
EuclideanMstTrace euclidean_minimum_spanning_tree_trace(const std::vector<Point2D>& points,std::size_t max_entries){
    const auto c=to_c(points);
    datamunge_algorithms_EuclideanMstTrace t{};
    base::check(datamunge_algorithms_euclidean_minimum_spanning_tree_trace(c.data(),c.size(),max_entries,&t));
    struct Guard{datamunge_algorithms_EuclideanMstTrace* p;~Guard(){datamunge_algorithms_EuclideanMstTrace_free(p);}}guard{&t};
    EuclideanMstTrace trace;
    trace.points=points;
    trace.kruskal.input_edges=edges_of(t.kruskal.input_edges,t.kruskal.input_count);
    trace.kruskal.steps.reserve(t.kruskal.step_count);
    for(std::size_t i=0;i<t.kruskal.step_count;++i){
        const auto& s=t.kruskal.steps[i];
        trace.kruskal.steps.push_back({s.input_index,s.root_u,s.root_v,s.accepted,s.components_after});
    }
    trace.kruskal.outcome={tree_of(t.kruskal.outcome.result),work_of(t.kruskal.outcome.work)};
    trace.kruskal.captured_entries=t.kruskal.captured_entries;
    trace.distance_evaluations=t.distance_evaluations;
    trace.captured_entries=t.captured_entries;
    return trace;
}
} // namespace datamunge::algorithms
