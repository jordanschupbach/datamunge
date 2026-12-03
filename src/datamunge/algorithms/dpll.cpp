/// @file dpll.cpp
/// @brief C++ API over the C DPLL kernels (datamunge/algorithms/dpll.h).
#include <datamunge/algorithms/dpll.h>
#include <datamunge/algorithms/dpll.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Compressed C view of nested clauses.
struct ClauseView {
  std::vector<std::size_t> offsets; ///< Offsets.
  std::vector<int> literals; ///< Literals.
  datamunge_algorithms_CnfClauses c{}; ///< The view.
  /// @brief Views @p clauses.
  /// @param clauses The CNF.
  explicit ClauseView(const std::vector<std::vector<int>>& clauses) {
    offsets.reserve(clauses.size()+1);offsets.push_back(0);
    for(const auto& k:clauses) {literals.insert(literals.end(),k.begin(),k.end());offsets.push_back(literals.size());}
    c.clause_count=clauses.size();c.offsets=offsets.data();c.literals=literals.data();
  }
};
/// @brief Converts C clauses.
/// @param c The clauses.
/// @return Nested clauses.
std::vector<std::vector<int>> convert(const datamunge_algorithms_CnfClauses& c) {
  std::vector<std::vector<int>> out;out.reserve(c.clause_count);
  for(std::size_t k=0;k<c.clause_count;++k) out.emplace_back(c.literals+c.offsets[k],c.literals+c.offsets[k+1]);
  return out;
}
/// @brief Converts a C result (not released).
/// @param r The C result.
/// @return The C++ result.
SatResult convert(const datamunge_algorithms_SatResult& r) {
  SatResult out;out.satisfiable=r.satisfiable;
  if(r.assignment) out.assignment.assign(r.assignment,r.assignment+r.assignment_size);
  return out;
}
/// @brief Converts C work counts.
/// @param w The C counts.
/// @return The C++ counts.
DpllWork convert(const datamunge_algorithms_DpllWork& w) {
  return {w.nodes,w.decisions,w.branches,w.unit_steps,w.pure_steps,w.conflicts,w.backtracks,w.max_depth,w.clause_visits,w.literal_visits};
}
/// @brief Runs the solver with work counts.
/// @param n Variable bound.
/// @param clauses The CNF.
/// @return Result and work.
DpllMeasurement measure(int n,const std::vector<std::vector<int>>& clauses) {
  const ClauseView v(clauses);datamunge_algorithms_SatResult r{};datamunge_algorithms_DpllWork w{};
  base::check(datamunge_algorithms_dpll_sat_work(n,&v.c,&r,&w));
  struct Owner {datamunge_algorithms_SatResult* p;~Owner(){datamunge_algorithms_SatResult_free(p);}} owner{&r};
  return {convert(r),convert(w)};
}
/// @brief One raw output of the caller's std::mt19937 (C callback; cannot throw).
std::uint32_t next32(void* engine) {return static_cast<std::uint32_t>((*static_cast<std::mt19937*>(engine))());}
} // namespace
SatResult dpll_sat(int n,const std::vector<std::vector<int>>& clauses) {
  const ClauseView v(clauses);datamunge_algorithms_SatResult r{};
  base::check(datamunge_algorithms_dpll_sat(n,&v.c,&r));
  struct Owner {datamunge_algorithms_SatResult* p;~Owner(){datamunge_algorithms_SatResult_free(p);}} owner{&r};
  return convert(r);
}
DpllMeasurement dpll_sat_work(int n,const std::vector<std::vector<int>>& clauses) {return measure(n,clauses);}
DpllTrace dpll_sat_trace(int n,const std::vector<std::vector<int>>& clauses,std::size_t limit) {
  const ClauseView v(clauses);datamunge_algorithms_DpllTrace t{};
  base::check(datamunge_algorithms_dpll_sat_trace(n,&v.c,limit,&t));
  struct Owner {datamunge_algorithms_DpllTrace* p;~Owner(){datamunge_algorithms_DpllTrace_free(p);}} owner{&t};
  DpllTrace out;out.num_vars=t.num_vars;out.clauses=convert(t.clauses);out.solve={convert(t.result),convert(t.work)};
  const std::size_t size=static_cast<std::size_t>(t.num_vars)+1;
  out.events.reserve(t.event_count);
  for(std::size_t i=0;i<t.event_count;++i) {
    const auto& e=t.events[i];const int* a=t.assignments+i*size;
    out.events.push_back({static_cast<DpllEventKind>(e.kind),e.node,e.parent,e.depth,e.literal,e.clause,std::vector<int>(a,a+size)});
  }
  out.captured_entries=t.captured_entries;
  return out;
}
bool cnf_assignment_satisfies(int n,const std::vector<std::vector<int>>& clauses,const std::vector<int>& a) {
  const ClauseView v(clauses);bool out=false;
  base::check(datamunge_algorithms_cnf_assignment_satisfies(n,&v.c,a.data(),a.size(),&out));
  return out;
}
std::vector<std::vector<int>> random_3sat_formula(int n,std::size_t m,std::mt19937& engine,std::size_t max_literals) {
  datamunge_algorithms_CnfClauses c{};
  base::check(datamunge_algorithms_random_3sat_formula_with(n,m,next32,&engine,max_literals,&c,nullptr));
  struct Owner {datamunge_algorithms_CnfClauses* p;~Owner(){datamunge_algorithms_CnfClauses_free(p);}} owner{&c};
  return convert(c);
}
} // namespace datamunge::algorithms
