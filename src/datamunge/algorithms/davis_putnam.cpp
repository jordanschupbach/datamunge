/// @file davis_putnam.cpp
/// @brief C++ API over the C Davis-Putnam kernel (datamunge/algorithms/davis_putnam.h).
#include <datamunge/algorithms/davis_putnam.h>
#include <datamunge/algorithms/davis_putnam.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Compressed C view of nested clauses.
struct FormulaView {
  std::vector<std::size_t> offsets; ///< Clause offsets.
  std::vector<int> literals;        ///< Literals.
  datamunge_algorithms_DpFormula c{}; ///< The view.
  /// @brief Views @p f.
  /// @param f The clauses.
  explicit FormulaView(const std::vector<std::vector<int>>& f) {
    offsets.reserve(f.size()+1);offsets.push_back(0);
    for(const auto& c:f) {literals.insert(literals.end(),c.begin(),c.end());offsets.push_back(literals.size());}
    c.clause_count=f.size();c.offsets=offsets.data();c.literals=literals.data();
  }
};
/// @brief Converts a C formula.
/// @param f The C formula.
/// @return Nested clauses.
std::vector<std::vector<int>> convert(const datamunge_algorithms_DpFormula& f) {
  std::vector<std::vector<int>> out;out.reserve(f.clause_count);
  for(std::size_t k=0;k<f.clause_count;++k) out.emplace_back(f.literals+f.offsets[k],f.literals+f.offsets[k+1]);
  return out;
}
} // namespace
bool davis_putnam(int num_vars,const std::vector<std::vector<int>>& clauses_in) {
  const FormulaView v(clauses_in);bool sat=false;
  base::check(datamunge_algorithms_davis_putnam(num_vars,&v.c,&sat));
  return sat;
}
DpTrace davis_putnam_trace(int num_vars,const std::vector<std::vector<int>>& clauses_in,
                          std::size_t max_clauses,std::size_t max_pairs,std::size_t max_trace_entries) {
  const FormulaView v(clauses_in);datamunge_algorithms_DpTrace t{};
  base::check(datamunge_algorithms_davis_putnam_trace(num_vars,&v.c,max_clauses,max_pairs,max_trace_entries,&t));
  struct Owner {datamunge_algorithms_DpTrace* p;~Owner(){datamunge_algorithms_DpTrace_free(p);}} owner{&t};
  DpTrace r;r.num_vars=t.num_vars;r.satisfiable=t.satisfiable;r.initial=convert(t.initial);
  r.steps.reserve(t.step_count);
  for(std::size_t k=0;k<t.step_count;++k) {
    const auto& s=t.steps[k];DpStep d;
    d.rule=static_cast<DpRule>(s.rule);d.literal=s.literal;d.before_clauses=s.before_clauses;
    d.positive_clauses=s.positive_clauses;d.negative_clauses=s.negative_clauses;d.pairs=s.pairs;
    d.tautologies=s.tautologies;d.duplicates=s.duplicates;d.after=convert(s.after);
    r.steps.push_back(std::move(d));
  }
  r.work={t.work.unit_steps,t.work.pure_steps,t.work.resolution_steps,t.work.resolution_pairs,
          t.work.tautological_resolvents,t.work.duplicate_resolvents,t.work.peak_clauses};
  return r;
}
std::vector<std::vector<int>> davis_putnam_grid_formula(std::size_t order,std::size_t max_clauses) {
  datamunge_algorithms_DpFormula f{};
  base::check(datamunge_algorithms_davis_putnam_grid_formula(order,max_clauses,&f));
  struct Owner {datamunge_algorithms_DpFormula* p;~Owner(){datamunge_algorithms_DpFormula_free(p);}} owner{&f};
  return convert(f);
}
} // namespace datamunge::algorithms
