/// @file cuthill_mckee.cpp
/// @brief C++ API over the C Cuthill-McKee kernel (datamunge/algorithms/cuthill_mckee.h).
#include <datamunge/algorithms/cuthill_mckee.h>
#include <datamunge/algorithms/cuthill_mckee.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Compressed copy of a nested adjacency list, viewable as a C pattern.
struct Csr {
  std::vector<std::size_t> offsets; ///< n+1 offsets.
  std::vector<int> entries; ///< Concatenated rows.
  /// @brief Flattens @p a.
  /// @param a Adjacency lists.
  explicit Csr(const std::vector<std::vector<int>>& a) {
    offsets.reserve(a.size()+1);offsets.push_back(0);
    std::size_t total=0;for(const auto& row:a) total+=row.size();
    entries.reserve(total);
    for(const auto& row:a) {entries.insert(entries.end(),row.begin(),row.end());offsets.push_back(entries.size());}
  }
  /// @brief The C view.
  /// @return Pattern borrowing this storage.
  datamunge_algorithms_SparsePattern view() {return {offsets.size()-1,offsets.data(),entries.data()};}
};
/// @brief Owns a library-built C pattern.
struct PatternOwner {
  datamunge_algorithms_SparsePattern p{};
  ~PatternOwner() {datamunge_algorithms_SparsePattern_free(&p);}
};
/// @brief Expands a C pattern into nested rows.
/// @param p The pattern.
/// @return Adjacency lists.
std::vector<std::vector<int>> nested(const datamunge_algorithms_SparsePattern& p) {
  std::vector<std::vector<int>> out(p.vertex_count);
  for(std::size_t i=0;i<p.vertex_count;++i) out[i].assign(p.entries+p.offsets[i],p.entries+p.offsets[i+1]);
  return out;
}
/// @brief Copies a C int array.
/// @param p Data.
/// @param n Count.
/// @return Owned vector.
std::vector<int> ints(const int* p,std::size_t n) {return n?std::vector<int>(p,p+n):std::vector<int>{};}
} // namespace

std::vector<int> cuthill_mckee(const std::vector<std::vector<int>>& a,bool reverse) {
  Csr g(a);auto v=g.view();std::vector<int> order(a.size());
  base::check(datamunge_algorithms_cuthill_mckee(&v,reverse,order.data()));
  return order;
}
CuthillMcKeeTrace cuthill_mckee_trace(const std::vector<std::vector<int>>& a,bool reverse,std::size_t max_vertices,std::size_t max_adjacency_entries) {
  Csr g(a);auto v=g.view();datamunge_algorithms_CuthillMcKeeTrace t{};
  base::check(datamunge_algorithms_cuthill_mckee_trace(&v,reverse,max_vertices,max_adjacency_entries,&t));
  struct Owner {datamunge_algorithms_CuthillMcKeeTrace* p;~Owner(){datamunge_algorithms_CuthillMcKeeTrace_free(p);}} owner{&t};
  const auto n=t.vertex_count;
  CuthillMcKeeTrace r;
  r.order=ints(t.order,n);r.position=ints(t.position,n);r.forward_order=ints(t.forward_order,n);
  r.degree=ints(t.degree,n);r.parent=ints(t.parent,n);r.level=ints(t.level,n);r.roots=ints(t.roots,t.root_count);
  r.steps.reserve(n);
  for(std::size_t i=0;i<n;++i) r.steps.push_back({t.steps[i].vertex,ints(t.enqueued+t.steps[i].first,t.steps[i].count)});
  r.adjacency_scans=t.adjacency_scans;r.neighbor_enqueues=t.neighbor_enqueues;
  return r;
}
std::vector<int> inverse_ordering(const std::vector<int>& order) {
  std::vector<int> position(order.size());
  base::check(datamunge_algorithms_inverse_ordering(order.data(),order.size(),position.data()));
  return position;
}
std::vector<std::vector<int>> permute_symmetric_pattern(const std::vector<std::vector<int>>& a,const std::vector<int>& order) {
  Csr g(a);auto v=g.view();PatternOwner out;
  base::check(datamunge_algorithms_permute_symmetric_pattern(&v,order.data(),order.size(),&out.p));
  return nested(out.p);
}
SymmetricPatternMetrics symmetric_pattern_metrics(const std::vector<std::vector<int>>& a,const std::vector<int>& order) {
  Csr g(a);auto v=g.view();datamunge_algorithms_SymmetricPatternMetrics m{};
  base::check(datamunge_algorithms_symmetric_pattern_metrics(&v,order.data(),order.size(),&m));
  struct Owner {datamunge_algorithms_SymmetricPatternMetrics* p;~Owner(){datamunge_algorithms_SymmetricPatternMetrics_free(p);}} owner{&m};
  SymmetricPatternMetrics r;
  r.bandwidth=m.bandwidth;r.lower_profile=m.lower_profile;r.upper_profile=m.upper_profile;r.edges=m.edges;
  r.lower_width.assign(m.lower_width,m.lower_width+m.size);r.upper_width.assign(m.upper_width,m.upper_width+m.size);
  return r;
}
SymmetricPatternCoordinates symmetric_pattern_coordinates(const std::vector<std::vector<int>>& a,const std::vector<int>& order,bool include_diagonal) {
  Csr g(a);auto v=g.view();datamunge_algorithms_SymmetricPatternCoordinates c{};
  base::check(datamunge_algorithms_symmetric_pattern_coordinates(&v,order.data(),order.size(),include_diagonal,&c));
  struct Owner {datamunge_algorithms_SymmetricPatternCoordinates* p;~Owner(){datamunge_algorithms_SymmetricPatternCoordinates_free(p);}} owner{&c};
  SymmetricPatternCoordinates r;
  r.row.assign(c.row,c.row+c.size);r.column.assign(c.column,c.column+c.size);
  return r;
}
std::vector<std::vector<int>> symmetric_band_pattern(std::size_t n,std::size_t width,std::size_t max_entries) {
  PatternOwner out;
  base::check(datamunge_algorithms_symmetric_band_pattern(n,width,max_entries,&out.p));
  return nested(out.p);
}
} // namespace datamunge::algorithms
