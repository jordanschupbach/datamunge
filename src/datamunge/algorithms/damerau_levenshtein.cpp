/// @file damerau_levenshtein.cpp
/// @brief C++ API over the C Damerau-Levenshtein kernels (datamunge/algorithms/damerau_levenshtein.h).
#include <datamunge/algorithms/damerau_levenshtein.h>
#include <datamunge/algorithms/damerau_levenshtein.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Converts a C shape.
/// @param s The C shape.
/// @return The C++ shape.
DamerauShape convert(const datamunge_algorithms_DamerauShape& s) {
  DamerauShape r;r.rows=s.rows;r.columns=s.columns;r.cells=s.cells;r.interior_cells=s.interior_cells;r.bound=s.bound;return r;
}
/// @brief C view of a C++ trace; cells are converted only when requested.
struct TraceView {
  std::vector<datamunge_algorithms_DamerauCell> cells; ///< Converted cells.
  datamunge_algorithms_DamerauTrace c{}; ///< The view.
  /// @brief Views @p t.
  /// @param t The trace.
  /// @param with_cells Whether to convert the cells.
  TraceView(const DamerauTrace& t,bool with_cells) {
    c.source=t.source.data();c.source_size=t.source.size();c.target=t.target.data();c.target_size=t.target.size();
    c.shape={t.shape.rows,t.shape.columns,t.shape.cells,t.shape.interior_cells,t.shape.bound};
    c.distance=t.distance;c.table=t.table.data();c.table_size=t.table.size();
    if(with_cells) {
      cells.reserve(t.cells.size());
      for(const auto& x:t.cells) cells.push_back({x.source_prefix,x.target_prefix,x.last_source,x.last_target,x.diagonal,
          x.insertion,x.deletion,x.transposition,x.value,static_cast<datamunge_algorithms_DamerauMove>(x.choice)});
      c.cells=cells.data();
    }
    c.cell_count=t.cells.size();
  }
};
} // namespace

DamerauShape damerau_shape(std::size_t n,std::size_t m) {
  datamunge_algorithms_DamerauShape s{};
  base::check(datamunge_algorithms_damerau_shape(n,m,&s));
  return convert(s);
}
std::size_t damerau_levenshtein_distance(const std::string& a,const std::string& b) {
  std::size_t out=0;
  base::check(datamunge_algorithms_damerau_levenshtein_distance(base::text(a),base::text(b),&out));
  return out;
}
DamerauTrace damerau_levenshtein_trace(const std::string& a,const std::string& b,std::size_t max_cells) {
  datamunge_algorithms_DamerauTrace t{};
  base::check(datamunge_algorithms_damerau_levenshtein_trace(base::text(a),base::text(b),max_cells,&t));
  struct Owner {datamunge_algorithms_DamerauTrace* p;~Owner(){datamunge_algorithms_DamerauTrace_free(p);}} owner{&t};
  DamerauTrace r;
  r.source=a;r.target=b;r.shape=convert(t.shape);r.distance=t.distance;
  r.table.assign(t.table,t.table+t.table_size);
  r.cells.reserve(t.cell_count);
  for(std::size_t k=0;k<t.cell_count;++k) {
    const auto& x=t.cells[k];DamerauCell c;
    c.source_prefix=x.source_prefix;c.target_prefix=x.target_prefix;c.last_source=x.last_source;c.last_target=x.last_target;
    c.diagonal=x.diagonal;c.insertion=x.insertion;c.deletion=x.deletion;c.transposition=x.transposition;c.value=x.value;
    c.choice=static_cast<DamerauMove>(x.choice);
    r.cells.push_back(c);
  }
  r.work={t.work.cells_evaluated,t.work.byte_comparisons,t.work.byte_matches,t.work.last_row_updates,
          t.work.eligible_transpositions,t.work.selected_transpositions};
  return r;
}
std::size_t damerau_prefix_distance(const DamerauTrace& t,std::size_t i,std::size_t j) {
  const TraceView v(t,false);std::size_t out=0;
  base::check(datamunge_algorithms_damerau_prefix_distance(&v.c,i,j,&out));
  return out;
}
std::vector<ByteEdit> damerau_edit_script(const DamerauTrace& t,std::size_t max_edits) {
  const TraceView v(t,true);datamunge_algorithms_ByteEditScript s{};
  base::check(datamunge_algorithms_damerau_edit_script(&v.c,max_edits,&s));
  struct Owner {datamunge_algorithms_ByteEditScript* p;~Owner(){datamunge_algorithms_ByteEditScript_free(p);}} owner{&s};
  std::vector<ByteEdit> edits;edits.reserve(s.count);
  for(std::size_t k=0;k<s.count;++k) {
    const auto& e=s.edits[k];
    edits.push_back({static_cast<DamerauMove>(e.kind),e.position,std::string(e.before.data,e.before.size),
                     std::string(e.after.data,e.after.size)});
  }
  return edits;
}
std::string apply_byte_edits(std::string source,const std::vector<ByteEdit>& edits) {
  std::vector<datamunge_algorithms_ByteEdit> c;c.reserve(edits.size());
  for(const auto& e:edits)
    c.push_back({static_cast<datamunge_algorithms_DamerauMove>(e.kind),e.position,base::text(e.before),base::text(e.after)});
  char* out=nullptr;std::size_t size=0;
  base::check(datamunge_algorithms_apply_byte_edits(base::text(source),c.data(),c.size(),&out,&size));
  base::CBuffer<char> owned(out);
  return std::string(out,size);
}
std::size_t optimal_string_alignment_distance(const std::string& a,const std::string& b) {
  std::size_t out=0;
  base::check(datamunge_algorithms_optimal_string_alignment_distance(base::text(a),base::text(b),&out));
  return out;
}
} // namespace datamunge::algorithms
