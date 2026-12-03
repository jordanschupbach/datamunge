/// @file quine_mccluskey.cpp
/// @brief C++ wrappers over the C Quine-McCluskey API (quine_mccluskey.h).
#include <datamunge/algorithms/quine_mccluskey.h>
#include <datamunge/algorithms/quine_mccluskey.hpp>
#include <datamunge/base/bridge.hpp>
#include <utility>
namespace datamunge::algorithms {
namespace {
using CRun = datamunge_algorithms_QuineMcCluskeyRun;
std::vector<Implicant> list(const datamunge_algorithms_ImplicantList& l) {
  std::vector<Implicant> out;
  out.reserve(l.count);
  for (std::size_t i = 0; i < l.count; ++i)
    out.push_back({l.items[i].bits, l.items[i].mask});
  return out;
}
std::vector<std::vector<int>>
terms(const datamunge_algorithms_PetrickTerms& t, std::size_t begin, std::size_t count) {
  std::vector<std::vector<int>> out;
  out.reserve(count);
  for (std::size_t k = begin; k < begin + count; ++k)
    out.emplace_back(t.ids + t.offsets[k], t.ids + t.offsets[k + 1]);
  return out;
}
QuineMcCluskeyRun solve(
    int                               n,
    const std::vector<std::uint32_t>& m,
    const std::vector<std::uint32_t>& d,
    const QuineMcCluskeyOptions&      o,
    bool                              capture) {
  const datamunge_algorithms_QuineMcCluskeyOptions co{
      o.max_variables,
      o.max_terms,
      o.max_pair_tests,
      o.max_chart_entries,
      o.max_trace_entries,
      {o.covering.max_candidates, o.covering.max_trace_entries}};
  CRun c{};
  base::check(datamunge_algorithms_quine_mccluskey_run(
      n, m.data(), m.size(), d.data(), d.size(), &co, capture ? 1 : 0, &c));
  base::Handle<CRun, datamunge_algorithms_QuineMcCluskeyRun_free> owned(&c);
  QuineMcCluskeyRun run;
  run.result.prime_implicants = list(c.prime_implicants);
  run.result.essential        = list(c.essential);
  run.result.minimal_cover    = list(c.minimal_cover);
  run.minterms.assign(c.minterms, c.minterms + c.minterm_count);
  run.dontcares.assign(c.dontcares, c.dontcares + c.dontcare_count);
  run.chart = terms(c.chart, 0, c.chart.count);
  run.rounds.reserve(c.round_count);
  for (std::size_t i = 0; i < c.round_count; ++i) {
    const auto& r = c.rounds[i];
    run.rounds.push_back(
        {list(r.terms), std::vector<bool>(r.used, r.used + r.terms.count), list(r.next), list(r.primes)});
  }
  run.covering.result.minimal_covers = terms(c.covering.minimal_covers, 0, c.covering.minimal_covers.count);
  run.covering.generated             = c.covering.generated;
  run.covering.stages.reserve(c.covering.stage_count);
  for (std::size_t k = 0; k < c.covering.stage_count; ++k) {
    const auto& s = c.covering.stages[k];
    run.covering.stages.push_back(
        {s.clause, s.generated, s.absorbed, terms(c.covering.stage_terms, s.term_begin, s.term_count)});
  }
  run.pair_tests = c.pair_tests;
  run.merges     = c.merges;
  return run;
}
} // namespace
std::string implicant_to_string(const Implicant& imp, int n) {
  char out[33];
  base::check(datamunge_algorithms_implicant_to_string({imp.bits, imp.mask}, n, out));
  return std::string(out);
}
QuineMcCluskeyRun quine_mccluskey_run(
    int                          n,
    std::vector<std::uint32_t>   m,
    std::vector<std::uint32_t>   d,
    const QuineMcCluskeyOptions& o) {
  return solve(n, m, d, o, false);
}
QuineMcCluskeyRun quine_mccluskey_trace(
    int                          n,
    std::vector<std::uint32_t>   m,
    std::vector<std::uint32_t>   d,
    const QuineMcCluskeyOptions& o) {
  return solve(n, m, d, o, true);
}
QuineMcCluskeyResult
quine_mccluskey(int n, std::vector<std::uint32_t> m, std::vector<std::uint32_t> d) {
  return quine_mccluskey_run(n, std::move(m), std::move(d)).result;
}
} // namespace datamunge::algorithms
