/// @file division.cpp
/// @brief C++ API over the C integer division kernels (datamunge/algorithms/division.h).
#include <datamunge/algorithms/division.h>
#include <datamunge/algorithms/division.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts a C wide value.
DivisionWideValue wide_of(const datamunge_algorithms_DivisionWideValue& w) { return {w.high, w.low, w.negative}; }
/// @brief Converts a C++ wide value.
datamunge_algorithms_DivisionWideValue to_c(const DivisionWideValue& w) { return {w.high, w.low, w.negative}; }
/// @brief Converts a C result.
DivResultEx result_of(const datamunge_algorithms_DivResultEx& r) { return {r.quotient, r.remainder, r.iterations}; }
/// @brief Converts a C analysis.
DivisionAnalysis analysis_of(const datamunge_algorithms_DivisionAnalysis& a) {
  DivisionAnalysis o;
  o.result                = result_of(a.result);
  o.valid_divisor         = a.valid_divisor;
  o.bit_steps             = a.bit_steps;
  o.comparison_tests      = a.comparison_tests;
  o.subtractions          = a.subtractions;
  o.additions             = a.additions;
  o.reciprocal_updates    = a.reciprocal_updates;
  o.decrements            = a.decrements;
  o.increments            = a.increments;
  o.hypothetical_restores = a.hypothetical_restores;
  return o;
}
/// @brief Converts static C pairs.
std::vector<std::pair<std::uint64_t, std::uint64_t>> pairs_of(const datamunge_algorithms_DivisionPair* p, std::size_t n) {
  std::vector<std::pair<std::uint64_t, std::uint64_t>> r;
  r.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    r.emplace_back(p[i].dividend, p[i].divisor);
  return r;
}
} // namespace
double division_wide_approximation(DivisionWideValue value) {
  return datamunge_algorithms_division_wide_approximation(to_c(value));
}
std::string division_wide_decimal(DivisionWideValue value) {
  char        buffer[DATAMUNGE_ALGORITHMS_DIVISION_DECIMAL_SIZE];
  std::size_t n = datamunge_algorithms_division_wide_decimal(to_c(value), buffer);
  return std::string(buffer, n);
}
DivResultEx restoring_divide(std::uint64_t n, std::uint64_t d) {
  return result_of(datamunge_algorithms_restoring_division_analyze(n, d).result);
}
DivResultEx non_restoring_divide(std::uint64_t n, std::uint64_t d) {
  return result_of(datamunge_algorithms_non_restoring_division_analyze(n, d).result);
}
DivResultEx newton_raphson_divide(std::uint64_t n, std::uint64_t d) {
  return integer_newton_division_analyze(n, d).result;
}
DivisionAnalysis restoring_division_analyze(std::uint64_t n, std::uint64_t d) {
  return analysis_of(datamunge_algorithms_restoring_division_analyze(n, d));
}
DivisionAnalysis non_restoring_division_analyze(std::uint64_t n, std::uint64_t d) {
  return analysis_of(datamunge_algorithms_non_restoring_division_analyze(n, d));
}
DivisionAnalysis integer_newton_division_analyze(std::uint64_t n, std::uint64_t d) {
  datamunge_algorithms_DivisionAnalysis a{};
  base::check(datamunge_algorithms_integer_newton_division_analyze(n, d, &a));
  return analysis_of(a);
}
RestoringDivisionTrace restoring_division_trace(std::uint64_t n, std::uint64_t d, std::size_t cap) {
  datamunge_algorithms_RestoringDivisionTrace c;
  base::check(datamunge_algorithms_restoring_division_trace(n, d, cap, &c));
  RestoringDivisionTrace t;
  t.dividend         = c.dividend;
  t.divisor          = c.divisor;
  t.analysis         = analysis_of(c.analysis);
  t.captured_entries = c.captured_entries;
  t.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    t.steps.push_back({s.bit, s.remainder_before, s.shifted, s.remainder_after, s.quotient_before, s.quotient_after,
                       s.subtracted});
  }
  return t;
}
NonRestoringDivisionTrace non_restoring_division_trace(std::uint64_t n, std::uint64_t d, std::size_t cap) {
  datamunge_algorithms_NonRestoringDivisionTrace c;
  base::check(datamunge_algorithms_non_restoring_division_trace(n, d, cap, &c));
  NonRestoringDivisionTrace t;
  t.dividend         = c.dividend;
  t.divisor          = c.divisor;
  t.analysis         = analysis_of(c.analysis);
  t.final_before     = wide_of(c.final_before);
  t.final_after      = wide_of(c.final_after);
  t.final_corrected  = c.final_corrected;
  t.captured_entries = c.captured_entries;
  t.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    t.steps.push_back({s.bit, s.quotient_before, s.quotient_after, s.incoming, wide_of(s.before), wide_of(s.shifted),
                       wide_of(s.after), s.subtracted, s.output_bit});
  }
  return t;
}
IntegerNewtonDivisionTrace integer_newton_division_trace(std::uint64_t n, std::uint64_t d, std::size_t cap) {
  datamunge_algorithms_IntegerNewtonDivisionTrace c{};
  base::check(datamunge_algorithms_integer_newton_division_trace(n, d, cap, &c));
  struct Guard {
    datamunge_algorithms_IntegerNewtonDivisionTrace* p;
    ~Guard() { datamunge_algorithms_IntegerNewtonDivisionTrace_free(p); }
  } guard{&c};
  IntegerNewtonDivisionTrace t;
  t.dividend            = c.dividend;
  t.divisor             = c.divisor;
  t.analysis            = analysis_of(c.analysis);
  t.rounded_denominator = c.rounded_denominator;
  t.seed                = c.seed;
  t.reciprocal          = c.reciprocal;
  t.quotient_estimate   = c.quotient_estimate;
  t.initial_quotient    = c.initial_quotient;
  t.estimate_clamped    = c.estimate_clamped;
  t.captured_entries    = c.captured_entries;
  t.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    t.steps.push_back({s.before, s.product, s.factor, s.after, s.residual_before, s.residual_after});
  }
  t.checks.reserve(c.check_count);
  for (std::size_t i = 0; i < c.check_count; ++i) {
    const auto& k = c.checks[i];
    t.checks.push_back({k.quotient_before, wide_of(k.tested_product), k.downward, k.changed, k.quotient_after});
  }
  return t;
}
std::vector<std::pair<std::uint64_t, std::uint64_t>> integer_newton_demo_pairs() {
  std::size_t n = 0;
  const auto* p = datamunge_algorithms_integer_newton_demo_pairs(&n);
  return pairs_of(p, n);
}
std::vector<std::pair<std::uint64_t, std::uint64_t>> nonrestoring_demo_pairs() {
  std::size_t n = 0;
  const auto* p = datamunge_algorithms_nonrestoring_demo_pairs(&n);
  return pairs_of(p, n);
}
std::vector<std::uint64_t> division_work_dividends() {
  std::size_t n = 0;
  const auto* p = datamunge_algorithms_division_work_dividends(&n);
  return std::vector<std::uint64_t>(p, p + n);
}
} // namespace datamunge::algorithms
