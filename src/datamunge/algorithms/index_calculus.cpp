/// @file index_calculus.cpp
/// @brief Index-calculus discrete logarithms (wrapper over datamunge/algorithms/index_calculus.h).
#include <datamunge/algorithms/index_calculus.h>
#include <datamunge/algorithms/index_calculus.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief C options of the C++ options.
datamunge_algorithms_IndexCalculusOptions coptions(const IndexCalculusOptions& o) {
  return {o.factor_base_bound, o.relation_attempts,  o.relation_surplus,
          o.max_sieve_entries, o.max_matrix_cells, o.max_history_entries};
}
/// @brief Owned copy of a C array.
std::vector<std::uint64_t> vec(const std::uint64_t* p, std::size_t n) {
  return n ? std::vector<std::uint64_t>(p, p + n) : std::vector<std::uint64_t>{};
}
/// @brief C++ copy of a C table.
IndexCalculusTable table_of(const datamunge_algorithms_IndexCalculusTable& c) {
  IndexCalculusTable t;
  t.p             = c.p;
  t.g             = c.g;
  t.bound         = c.bound;
  t.order_factors = vec(c.order_factors, c.order_factor_count);
  t.factor_base   = vec(c.factor_base, c.factor_base_count);
  t.logarithms    = vec(c.logarithms, c.logarithm_count);
  t.query_state   = c.query_state;
  t.status        = static_cast<IndexCalculusStatus>(c.status);
  t.work = {c.work.relation_attempts, c.work.accepted_relations, c.work.divisibility_tests, c.work.field_pivots,
            c.work.row_eliminations};
  return t;
}
/// @brief Borrowed C view of a C++ table.
datamunge_algorithms_IndexCalculusTable view_of(const IndexCalculusTable& t) {
  datamunge_algorithms_IndexCalculusTable c{};
  c.p                  = t.p;
  c.g                  = t.g;
  c.bound              = t.bound;
  c.order_factors      = const_cast<std::uint64_t*>(t.order_factors.data());
  c.order_factor_count = t.order_factors.size();
  c.factor_base        = const_cast<std::uint64_t*>(t.factor_base.data());
  c.factor_base_count  = t.factor_base.size();
  c.logarithms         = const_cast<std::uint64_t*>(t.logarithms.data());
  c.logarithm_count    = t.logarithms.size();
  c.query_state        = t.query_state;
  c.status             = static_cast<int>(t.status);
  return c;
}
} // namespace
IndexCalculusTable index_calculus_prepare(
    std::uint64_t        g,
    std::uint64_t        p,
    std::uint64_t        seed,
    IndexCalculusOptions options) {
  const auto                              o = coptions(options);
  datamunge_algorithms_IndexCalculusTable c{};
  base::check(datamunge_algorithms_index_calculus_prepare(g, p, seed, &o, &c));
  base::Handle<datamunge_algorithms_IndexCalculusTable, datamunge_algorithms_IndexCalculusTable_free> owned(&c);
  return table_of(c);
}
IndexCalculusPreparationTrace index_calculus_prepare_trace(
    std::uint64_t        g,
    std::uint64_t        p,
    std::uint64_t        seed,
    IndexCalculusOptions options) {
  const auto                                         o = coptions(options);
  datamunge_algorithms_IndexCalculusPreparationTrace c{};
  base::check(datamunge_algorithms_index_calculus_prepare_trace(g, p, seed, &o, &c));
  base::Handle<datamunge_algorithms_IndexCalculusPreparationTrace,
               datamunge_algorithms_IndexCalculusPreparationTrace_free>
                                owned(&c);
  IndexCalculusPreparationTrace out;
  out.table   = table_of(c.table);
  const auto k = c.table.factor_base_count;
  out.relations.reserve(c.relation_count);
  for (std::size_t i = 0; i < c.relation_count; ++i) {
    const auto& r = c.relations[i];
    out.relations.push_back({r.attempt, r.exponent, r.residue, vec(r.powers, k)});
  }
  out.stages.reserve(c.stage_count);
  for (std::size_t i = 0; i < c.stage_count; ++i) {
    const auto& s = c.stages[i];
    out.stages.push_back({s.prime, s.modulus, s.rank, vec(s.solution, s.solution_count)});
  }
  return out;
}
IndexCalculusQuery
index_calculus_query(const IndexCalculusTable& table, std::uint64_t h, std::size_t max_attempts) {
  const auto                              view = view_of(table);
  datamunge_algorithms_IndexCalculusQuery c{};
  base::check(datamunge_algorithms_index_calculus_query(&view, h, max_attempts, &c));
  base::Handle<datamunge_algorithms_IndexCalculusQuery, datamunge_algorithms_IndexCalculusQuery_free> owned(&c);
  IndexCalculusQuery q;
  q.result             = {c.result.x, c.result.found};
  q.attempts           = c.attempts;
  q.divisibility_tests = c.divisibility_tests;
  q.shift              = c.shift;
  q.residue            = c.residue;
  q.powers             = vec(c.powers, c.power_count);
  return q;
}
DiscreteLogResult
index_calculus(std::uint64_t g, std::uint64_t h, std::uint64_t p, std::uint64_t seed) {
  datamunge_algorithms_DiscreteLogResult r{};
  base::check(datamunge_algorithms_index_calculus(g, h, p, seed, &r));
  return {r.x, r.found};
}
} // namespace datamunge::algorithms
