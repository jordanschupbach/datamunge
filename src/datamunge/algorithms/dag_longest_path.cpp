/// @file
/// @brief C++ API over the C DAG longest-path kernel (datamunge/algorithms/dag_longest_path.h).
#include <datamunge/algorithms/dag_longest_path.h>
#include <datamunge/algorithms/dag_longest_path.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Copies C++ edge tuples into C edges.
/// @param edges The edges.
/// @return C copies.
std::vector<datamunge_algorithms_WeightedEdge> to_c(const std::vector<WeightedEdge>& edges) {
  std::vector<datamunge_algorithms_WeightedEdge> c;c.reserve(edges.size());
  for(const auto& [u,v,w]:edges) c.push_back({u,v,w});
  return c;
}
/// @brief Converts a C result (not released here).
/// @param r The result.
/// @return The C++ result.
LongestPathResult result_of(const datamunge_algorithms_LongestPathResult& r) {
  LongestPathResult o;
  o.distance.assign(r.distance,r.distance+r.n);
  o.predecessor.assign(r.predecessor,r.predecessor+r.n);
  return o;
}
} // namespace

LongestPathResult dag_longest_paths(std::size_t n,const std::vector<WeightedEdge>& edges,std::size_t source) {
  const auto c=to_c(edges);
  datamunge_algorithms_LongestPathResult r{};
  base::check(datamunge_algorithms_dag_longest_paths(n,c.data(),c.size(),source,&r));
  struct Guard{datamunge_algorithms_LongestPathResult* p;~Guard(){datamunge_algorithms_LongestPathResult_free(p);}}guard{&r};
  return result_of(r);
}
DagLongestPathTrace dag_longest_paths_trace(std::size_t n,const std::vector<WeightedEdge>& edges,std::size_t source,std::size_t max_vertices,std::size_t max_edges) {
  const auto c=to_c(edges);
  datamunge_algorithms_DagLongestPathTrace ct{};
  base::check(datamunge_algorithms_dag_longest_paths_trace(n,c.data(),c.size(),source,max_vertices,max_edges,&ct));
  struct Guard{datamunge_algorithms_DagLongestPathTrace* p;~Guard(){datamunge_algorithms_DagLongestPathTrace_free(p);}}guard{&ct};
  DagLongestPathTrace t;
  t.source=ct.source;
  t.edges=edges;
  t.result=result_of(ct.result);
  t.predecessor_edge.assign(ct.predecessor_edge,ct.predecessor_edge+ct.result.n);
  t.topological_order.assign(ct.topological_order,ct.topological_order+ct.result.n);
  t.relaxations.reserve(ct.relaxation_count);
  for(std::size_t i=0;i<ct.relaxation_count;++i) {
    const auto& x=ct.relaxations[i];
    t.relaxations.push_back({x.edge_index,x.from_distance,x.previous_distance,x.candidate,x.improved});
  }
  t.work={ct.work.topological_pops,ct.work.topological_edge_visits,ct.work.reachable_vertices,ct.work.relaxation_attempts,ct.work.improvements};
  return t;
}
DagPath dag_longest_path_to(const DagLongestPathTrace& t,std::size_t target) {
  const auto c=to_c(t.edges);
  datamunge_algorithms_DagPath cp{};
  base::check(datamunge_algorithms_dag_longest_path_to(t.source,c.data(),c.size(),t.result.distance.data(),t.result.distance.size(),
      t.result.predecessor.data(),t.result.predecessor.size(),t.predecessor_edge.data(),t.predecessor_edge.size(),target,&cp));
  struct Guard{datamunge_algorithms_DagPath* p;~Guard(){datamunge_algorithms_DagPath_free(p);}}guard{&cp};
  DagPath p;
  p.found=cp.found;
  p.vertices.assign(cp.vertices,cp.vertices+cp.vertex_count);
  p.edge_indices.assign(cp.edge_indices,cp.edge_indices+cp.edge_count);
  p.weight=cp.weight;
  return p;
}
std::vector<WeightedEdge> dag_forward_band_edges(std::size_t n,std::size_t width,double weight,std::size_t max_edges) {
  datamunge_algorithms_WeightedEdge* e=nullptr;std::size_t count=0;
  base::check(datamunge_algorithms_dag_forward_band_edges(n,width,weight,max_edges,&e,&count));
  base::CBuffer<datamunge_algorithms_WeightedEdge> owner(e);
  std::vector<WeightedEdge> edges;edges.reserve(count);
  for(std::size_t i=0;i<count;++i) edges.emplace_back(e[i].u,e[i].v,e[i].weight);
  return edges;
}
} // namespace datamunge::algorithms
