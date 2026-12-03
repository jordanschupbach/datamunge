/// @file christofides.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/christofides.h).
#include <datamunge/algorithms/christofides.h>
#include <datamunge/algorithms/christofides.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
/// @brief Helpers for christofides.cpp.
namespace {
/// @brief Borrowed row pointers and widths of a (possibly ragged) matrix.
struct Rows {
  std::vector<const double*> rows;   ///< Row data pointers.
  std::vector<std::size_t>   widths; ///< Row widths.
  /// @brief Views @p d.
  /// @param d Borrowed matrix.
  explicit Rows(const std::vector<std::vector<double>>& d) {
    rows.reserve(d.size());widths.reserve(d.size());
    for(const auto& row:d){rows.push_back(row.data());widths.push_back(row.size());}
  }
};
/// @brief Copy of a C array (empty for a null pointer).
/// @param p Borrowed C array.
/// @param n Element count.
/// @return Owned vector.
std::vector<std::size_t> copy(const std::size_t* p,std::size_t n) {
  return n?std::vector<std::size_t>(p,p+n):std::vector<std::size_t>{};
}
/// @brief Copy of C weighted edges as tuples.
/// @param p Borrowed C edges.
/// @param n Edge count.
/// @return Owned (u,v,weight) tuples.
std::vector<WeightedEdge> edges(const datamunge_algorithms_WeightedEdge* p,std::size_t n) {
  std::vector<WeightedEdge> out;out.reserve(n);
  for(std::size_t i=0;i<n;++i)out.emplace_back(p[i].u,p[i].v,p[i].weight);
  return out;
}
/// @brief Converts a C tour.
/// @param c Borrowed C result.
/// @return Owned C++ result.
TourResult convert(const datamunge_algorithms_TourResult& c) {
  TourResult r;r.tour=copy(c.tour,c.tour_size);r.cost=c.cost;return r;
}
/// @brief Converts C++ options.
/// @param o C++ options.
/// @return C options.
datamunge_algorithms_ChristofidesOptions coptions(ChristofidesOptions o) {return {o.max_odd_vertices,o.max_matching_states};}
/// @brief Owned square matrix from a row-major C buffer.
/// @param p Borrowed n*n values.
/// @param n Order.
/// @return Owned rows.
std::vector<std::vector<double>> matrix(const double* p,std::size_t n) {
  std::vector<std::vector<double>> d(n,std::vector<double>(n));
  for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<n;++j)d[i][j]=p[i*n+j];
  return d;
}
} // namespace
bool is_tsp_metric(const std::vector<std::vector<double>>& distance,double tolerance) {
  const Rows r(distance);bool out=false;
  base::check(datamunge_algorithms_is_tsp_metric(r.rows.data(),r.widths.data(),distance.size(),tolerance,&out));
  return out;
}
std::vector<std::vector<double>> euclidean_tsp_distances(const std::vector<std::pair<double,double>>& points) {
  std::vector<double> flat;flat.reserve(2*points.size());
  for(const auto& [x,y]:points)flat.push_back(x),flat.push_back(y);
  std::vector<double> d(points.size()*points.size());
  base::check(datamunge_algorithms_euclidean_tsp_distances(flat.data(),points.size(),d.data()));
  return matrix(d.data(),points.size());
}
std::vector<std::vector<double>> hub_tsp_distances(std::size_t leaves,double spoke,double rim) {
  double* raw=nullptr;std::size_t n=0;
  base::check(datamunge_algorithms_hub_tsp_distances(leaves,spoke,rim,&raw,&n));
  base::CBuffer<double> owned(raw);
  return matrix(raw,n);
}
TourResult christofides_tsp(const std::vector<std::vector<double>>& distance,std::size_t start) {
  return christofides_tsp_with_options(distance,start,{});
}
TourResult christofides_tsp_with_options(const std::vector<std::vector<double>>& distance,std::size_t start,ChristofidesOptions options) {
  const Rows r(distance);
  struct Owner {
    datamunge_algorithms_TourResult c{};
    ~Owner() {datamunge_algorithms_TourResult_free(&c);}
  } owner;
  base::check(datamunge_algorithms_christofides_tsp(r.rows.data(),r.widths.data(),distance.size(),start,coptions(options),&owner.c));
  return convert(owner.c);
}
ChristofidesTrace christofides_trace(const std::vector<std::vector<double>>& distance,std::size_t start,ChristofidesOptions options) {
  const Rows r(distance);
  struct Owner {
    datamunge_algorithms_ChristofidesTrace c{};
    ~Owner() {datamunge_algorithms_ChristofidesTrace_free(&c);}
  } owner;
  base::check(datamunge_algorithms_christofides_trace(r.rows.data(),r.widths.data(),distance.size(),start,coptions(options),&owner.c));
  const auto& c=owner.c;
  ChristofidesTrace out;
  out.result=convert(c.result);
  out.tree=edges(c.tree,c.tree_count);
  out.odd_vertices=copy(c.odd_vertices,c.odd_count);
  out.matching=edges(c.matching,c.matching_count);
  out.euler_vertices=copy(c.euler_vertices,c.euler_vertex_count);
  out.euler_edge_ids=copy(c.euler_edge_ids,c.euler_edge_id_count);
  out.kept_positions=copy(c.kept_positions,c.kept_position_count);
  out.tree_cost=c.tree_cost;out.matching_cost=c.matching_cost;out.euler_cost=c.euler_cost;
  out.work={c.work.input_entries,c.work.complete_edges,c.work.kruskal_candidates,c.work.matching_table_entries,
            c.work.matching_masks,c.work.matching_candidates,c.work.euler_edge_visits,c.work.shortcut_vertices};
  return out;
}
} // namespace datamunge::algorithms
