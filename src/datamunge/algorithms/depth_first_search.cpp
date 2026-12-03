/// @file depth_first_search.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/depth_first_search.h).
#include <datamunge/algorithms/depth_first_search.h>
#include <datamunge/algorithms/depth_first_search.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
/// @brief Helpers for depth_first_search.cpp.
namespace {
/// @brief Interleaved (u, v) copy of an edge list.
/// @param edges Borrowed endpoint pairs.
/// @return Owned flat copy.
std::vector<std::size_t> flat(const std::vector<std::pair<std::size_t,std::size_t>>& edges) {
  std::vector<std::size_t> out;out.reserve(2*edges.size());
  for(const auto& [u,v]:edges)out.push_back(u),out.push_back(v);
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
  BasicPathResult r;r.path=copy(c.path,c.path_size);r.expanded=c.expanded;r.found=c.found;return r;
}
/// @brief Runs a C trace producer and converts (and releases) its trace.
/// @param fn Producer taking the output trace.
/// @return Owned C++ trace.
template<class Fn> DepthFirstTrace trace(Fn&& fn) {
  struct Owner {
    datamunge_algorithms_DepthFirstTrace c{};
    ~Owner() {datamunge_algorithms_DepthFirstTrace_free(&c);}
  } owner;
  base::check(fn(&owner.c));
  const auto& c=owner.c;
  DepthFirstTrace out;
  out.result=convert(c.result);out.n=c.n;out.start=c.start;out.goal=c.goal;out.goal_requested=c.goal_requested;
  out.edges.reserve(c.edge_count);
  for(std::size_t i=0;i<c.edge_count;++i)out.edges.emplace_back(c.edges[2*i],c.edges[2*i+1]);
  out.preorder=copy(c.preorder,c.preorder_size);out.postorder=copy(c.postorder,c.postorder_size);
  out.parent=copy(c.parent,c.n);out.parent_edge=copy(c.parent_edge,c.n);out.depth=copy(c.depth,c.n);
  out.discovered_at=copy(c.discovered_at,c.n);out.finished_at=copy(c.finished_at,c.n);
  out.state.reserve(c.n);
  for(std::size_t v=0;v<c.n;++v)out.state.push_back(static_cast<DepthFirstState>(c.state[v]));
  out.events.reserve(c.event_count);
  for(std::size_t i=0;i<c.event_count;++i) {
    const auto& e=c.events[i];
    out.events.push_back({static_cast<DepthFirstEventKind>(e.kind),e.vertex,e.neighbor,e.edge_index,e.depth,e.stack_size,
                          static_cast<DepthFirstState>(e.neighbor_state)});
  }
  out.work={c.work.discovered,c.work.finished,c.work.edges_examined,c.work.unseen_edges,c.work.active_edges,
            c.work.finished_edges,c.work.max_stack_size};
  return out;
}
/// @brief Converts C++ options.
/// @param o C++ options.
/// @return C options.
datamunge_algorithms_DepthFirstOptions coptions(DepthFirstOptions o) {return {o.max_vertices,o.max_edges,o.max_events};}
} // namespace
BasicPathResult depth_first_search(std::size_t n,const std::vector<std::pair<std::size_t,std::size_t>>& edges,std::size_t start,std::size_t goal) {
  const auto e=flat(edges);
  struct Owner {
    datamunge_algorithms_BasicPathResult c{};
    ~Owner() {datamunge_algorithms_BasicPathResult_free(&c);}
  } owner;
  base::check(datamunge_algorithms_depth_first_search(n,e.data(),edges.size(),start,goal,&owner.c));
  return convert(owner.c);
}
DepthFirstTrace depth_first_search_trace(std::size_t n,const std::vector<std::pair<std::size_t,std::size_t>>& edges,std::size_t start,std::size_t goal,DepthFirstOptions options) {
  const auto e=flat(edges);
  return trace([&](datamunge_algorithms_DepthFirstTrace* out) {
    return datamunge_algorithms_depth_first_search_trace(n,e.data(),edges.size(),start,goal,coptions(options),out);
  });
}
DepthFirstTrace depth_first_traversal(std::size_t n,const std::vector<std::pair<std::size_t,std::size_t>>& edges,std::size_t start,DepthFirstOptions options) {
  const auto e=flat(edges);
  return trace([&](datamunge_algorithms_DepthFirstTrace* out) {
    return datamunge_algorithms_depth_first_traversal(n,e.data(),edges.size(),start,coptions(options),out);
  });
}
std::vector<std::pair<std::size_t,std::size_t>> rooted_tree_edges(std::size_t n,std::size_t branching,std::size_t max_edges) {
  std::size_t* raw=nullptr;std::size_t count=0;
  base::check(datamunge_algorithms_rooted_tree_edges(n,branching,max_edges,&raw,&count));
  base::CBuffer<std::size_t> owned(raw);
  std::vector<std::pair<std::size_t,std::size_t>> out;out.reserve(count);
  for(std::size_t i=0;i<count;++i)out.push_back({raw[2*i],raw[2*i+1]});
  return out;
}
} // namespace datamunge::algorithms
