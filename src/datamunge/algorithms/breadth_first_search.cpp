/// @file breadth_first_search.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/breadth_first_search.h).
#include <datamunge/algorithms/breadth_first_search.h>
#include <datamunge/algorithms/breadth_first_search.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
/// @brief Helpers for breadth_first_search.cpp.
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
/// @brief Converts a C result.
/// @param c Borrowed C result.
/// @return Owned C++ result.
UnweightedSearchResult convert(const datamunge_algorithms_UnweightedSearchResult& c) {
    UnweightedSearchResult r;r.path=copy(c.path,c.path_size);r.order=copy(c.order,c.order_size);r.found=c.found;
    return r;
}
/// @brief Runs a C trace producer and converts (and releases) its trace.
/// @param fn Producer taking the output trace.
/// @return Owned C++ trace.
template<class Fn> BreadthFirstTrace trace(Fn&& fn) {
    struct Owner {
        datamunge_algorithms_BreadthFirstTrace c{};
        ~Owner() {datamunge_algorithms_BreadthFirstTrace_free(&c);}
    } owner;
    base::check(fn(&owner.c));
    const auto& c=owner.c;
    BreadthFirstTrace out;
    out.result=convert(c.result);
    out.distance=copy(c.distance,c.vertex_count);out.predecessor=copy(c.predecessor,c.vertex_count);
    out.steps.reserve(c.step_count);
    for (std::size_t i=0;i<c.step_count;++i) {
        const auto& s=c.steps[i];BreadthFirstStep step;
        step.vertex=s.vertex;step.depth=s.depth;step.queue_size_before=s.queue_size_before;
        step.queue_size_after=s.queue_size_after;
        if (c.queues_recorded) step.queue_before=copy(c.queue_values+s.queue_offset,s.queue_size_before);
        step.discovered=copy(c.discovered_values+s.discovered_offset,s.discovered_size);
        step.edges_examined=s.edges_examined;step.reached_goal=s.reached_goal;
        out.steps.push_back(std::move(step));
    }
    out.layer_counts=copy(c.layer_counts,c.layer_count);
    out.vertices_enqueued=c.vertices_enqueued;out.max_queue_size=c.max_queue_size;
    out.edges_examined=c.edges_examined;out.adjacency_entries=c.adjacency_entries;
    out.directed=c.directed;out.queues_recorded=c.queues_recorded;out.goal_requested=c.goal_requested;
    return out;
}
} // namespace
UnweightedSearchResult breadth_first_search(std::size_t n,
    const std::vector<std::pair<std::size_t,std::size_t>>& edges,std::size_t start,std::size_t goal,bool directed) {
    const auto e=flat(edges);
    struct Owner {
        datamunge_algorithms_UnweightedSearchResult c{};
        ~Owner() {datamunge_algorithms_UnweightedSearchResult_free(&c);}
    } owner;
    base::check(datamunge_algorithms_breadth_first_search(n,e.data(),edges.size(),start,goal,directed,&owner.c));
    return convert(owner.c);
}
BreadthFirstTrace breadth_first_search_trace(std::size_t n,
    const std::vector<std::pair<std::size_t,std::size_t>>& edges,std::size_t start,std::size_t goal,bool directed,bool capture_queue) {
    const auto e=flat(edges);
    return trace([&](datamunge_algorithms_BreadthFirstTrace* out) {
        return datamunge_algorithms_breadth_first_search_trace(n,e.data(),edges.size(),start,goal,directed,capture_queue,out);
    });
}
BreadthFirstTrace breadth_first_traversal(std::size_t n,
    const std::vector<std::pair<std::size_t,std::size_t>>& edges,std::size_t start,bool directed,bool capture_queue) {
    const auto e=flat(edges);
    return trace([&](datamunge_algorithms_BreadthFirstTrace* out) {
        return datamunge_algorithms_breadth_first_traversal(n,e.data(),edges.size(),start,directed,capture_queue,out);
    });
}
} // namespace datamunge::algorithms
