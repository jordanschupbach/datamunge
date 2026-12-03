/// @file lucas_primality.cpp
/// @brief C++ wrappers over the C Lucas primality API (lucas_primality.h).
#include <datamunge/algorithms/lucas_primality.h>
#include <datamunge/algorithms/lucas_primality.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Copy a C analysis into the owned C++ record.
LucasPrimalityAnalysis convert(const datamunge_algorithms_LucasPrimalityAnalysis& c) {
  LucasPrimalityAnalysis a;
  a.n                      = c.n;
  a.stop                   = static_cast<LucasPrimalityStop>(c.stop);
  a.conclusive             = c.conclusive;
  a.prime                  = c.prime;
  a.factorization_complete = c.factorization_complete;
  a.remaining              = c.remaining;
  a.factors.reserve(c.factor_count);
  for (std::size_t i = 0; i < c.factor_count; ++i)
    a.factors.push_back({c.factors[i].prime, c.factors[i].exponent});
  a.witness        = c.witness;
  a.composite_base = c.composite_base;
  a.work = {c.work.trial_divisors, c.work.successful_divisions, c.work.bases, c.work.powers};
  return a;
}
} // namespace
LucasPrimalityAnalysis
lucas_primality_analyze(std::uint64_t n, std::size_t max_trial_divisors, std::size_t max_bases) {
  datamunge_algorithms_LucasPrimalityAnalysis c;
  base::check(datamunge_algorithms_lucas_primality_analyze(n, max_trial_divisors, max_bases, &c));
  return convert(c);
}
LucasPrimalityTrace lucas_primality_trace(
    std::uint64_t n,
    std::size_t   max_trial_divisors,
    std::size_t   max_bases,
    std::size_t   max_entries) {
  datamunge_algorithms_LucasPrimalityTrace c{};
  base::check(datamunge_algorithms_lucas_primality_trace(n, max_trial_divisors, max_bases, max_entries, &c));
  base::Handle<datamunge_algorithms_LucasPrimalityTrace, datamunge_algorithms_LucasPrimalityTrace_free> owned(&c);
  LucasPrimalityTrace t;
  t.analysis = convert(c.analysis);
  t.factor_steps.reserve(c.factor_step_count);
  for (std::size_t i = 0; i < c.factor_step_count; ++i) {
    const auto& s = c.factor_steps[i];
    t.factor_steps.push_back({s.divisor, s.before, s.after, s.multiplicity});
  }
  t.powers.reserve(c.power_count);
  for (std::size_t i = 0; i < c.power_count; ++i) {
    const auto& p = c.powers[i];
    t.powers.push_back({p.base, p.factor, p.exponent, p.residue, p.passed});
  }
  t.bases.reserve(c.base_count);
  for (std::size_t i = 0; i < c.base_count; ++i) {
    const auto& b = c.bases[i];
    t.bases.push_back({b.base, b.fermat_passed, b.rejected_factor, b.accepted});
  }
  t.captured_entries = c.captured_entries;
  return t;
}
bool lucas_primality_test(std::uint64_t n) {
  bool out = false;
  base::check(datamunge_algorithms_lucas_primality_test(n, &out));
  return out;
}
std::vector<LucasPrimalityAnalysis> lucas_primality_census(std::uint64_t first, std::uint64_t last) {
  datamunge_algorithms_LucasPrimalityAnalysis* rows  = nullptr;
  std::size_t                                  count = 0;
  base::check(datamunge_algorithms_lucas_primality_census(first, last, &rows, &count));
  base::CBuffer<datamunge_algorithms_LucasPrimalityAnalysis> owned(rows);
  std::vector<LucasPrimalityAnalysis> out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i)
    out.push_back(convert(rows[i]));
  return out;
}
} // namespace datamunge::algorithms
