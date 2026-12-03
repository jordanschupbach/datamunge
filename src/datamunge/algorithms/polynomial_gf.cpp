#include <datamunge/algorithms/polynomial_gf.hpp>
/// @file polynomial_gf.cpp
/// @brief C++ wrappers over the C prime-field polynomial API (polynomial_gf.h).
#include <datamunge/algorithms/polynomial_gf.h>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
using CPoly = datamunge_algorithms_GFPoly;
/// @brief Copy owned C coefficients into a GFPoly.
/// @param f C polynomial (unchanged).
/// @return Owned copy.
GFPoly poly(const CPoly& f) {
  return f.size ? GFPoly(f.coefficients, f.coefficients + f.size) : GFPoly();
}
/// @brief Copy a C int64 array into a vector.
/// @param p Elements (may be null when n is zero).
/// @param n Element count.
/// @return Owned copy.
std::vector<std::int64_t> values(const std::int64_t* p, std::size_t n) {
  return n ? std::vector<std::int64_t>(p, p + n) : std::vector<std::int64_t>();
}
/// @brief Take ownership of a C polynomial and return it as GFPoly.
/// @param f C polynomial, released here.
/// @return Owned copy.
GFPoly take(CPoly& f) {
  base::Handle<CPoly, datamunge_algorithms_GFPoly_free> owned(&f);
  return poly(f);
}
/// @brief Take ownership of a C factor array and return it as a vector of GFPoly.
/// @param p Library-allocated array, released here.
/// @param n Number of factors.
/// @return Owned copies.
std::vector<GFPoly> take_factors(CPoly* p, std::size_t n) {
  struct Owner {
    CPoly* p;
    std::size_t n;
    ~Owner() { datamunge_algorithms_GFPoly_array_free(p, n); }
  } owner{p, n};
  std::vector<GFPoly> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) out.push_back(poly(p[i]));
  return out;
}
/// @brief Take ownership of a C root array.
/// @param p Library-allocated roots, released here.
/// @param n Root count.
/// @return Owned copy.
std::vector<std::int64_t> take_roots(std::int64_t* p, std::size_t n) {
  base::CBuffer<std::int64_t> owned(p);
  return values(p, n);
}
datamunge_algorithms_ChienOptions copts(const ChienOptions& o) {
  return {o.max_points, o.max_term_products, o.max_generator_steps};
}
datamunge_algorithms_CantorZassenhausOptions copts(const CantorZassenhausOptions& o) {
  return {o.seed, o.max_random_trials, o.max_modular_products};
}
} // namespace
GFPoly poly_normalize_gf(const GFPoly& f, std::int64_t p) {
  CPoly out{};
  base::check(datamunge_algorithms_poly_normalize_gf(f.data(), f.size(), p, &out));
  return take(out);
}
GFPoly poly_multiply_gf(const GFPoly& a, const GFPoly& b, std::int64_t p) {
  CPoly out{};
  base::check(datamunge_algorithms_poly_multiply_gf(a.data(), a.size(), b.data(), b.size(), p, &out));
  return take(out);
}
PolyDivMod poly_divmod_gf(const GFPoly& a, const GFPoly& b, std::int64_t p) {
  datamunge_algorithms_PolyDivMod out{};
  base::check(datamunge_algorithms_poly_divmod_gf(a.data(), a.size(), b.data(), b.size(), p, &out));
  base::Handle<datamunge_algorithms_PolyDivMod, datamunge_algorithms_PolyDivMod_free> owned(&out);
  return {poly(out.quotient), poly(out.remainder)};
}
PolynomialDivisionTrace poly_divmod_gf_trace(const GFPoly& a, const GFPoly& b, std::int64_t p,
                                             PolynomialDivisionOptions options) {
  const datamunge_algorithms_PolynomialDivisionOptions o{options.max_steps, options.max_trace_entries};
  datamunge_algorithms_PolynomialDivisionTrace c{};
  base::check(datamunge_algorithms_poly_divmod_gf_trace(a.data(), a.size(), b.data(), b.size(), p, &o, &c));
  base::Handle<datamunge_algorithms_PolynomialDivisionTrace, datamunge_algorithms_PolynomialDivisionTrace_free> owned(
      &c);
  PolynomialDivisionTrace t;
  t.result              = {poly(c.result.quotient), poly(c.result.remainder)};
  t.dividend            = poly(c.dividend);
  t.divisor             = poly(c.divisor);
  t.has_inverse         = c.has_inverse;
  t.leading_inverse     = c.leading_inverse;
  t.coefficient_updates = c.coefficient_updates;
  t.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    t.steps.push_back({s.shift, s.coefficient, poly(s.before), poly(s.after), poly(s.quotient)});
  }
  return t;
}
GFPoly poly_gcd_gf(const GFPoly& a, const GFPoly& b, std::int64_t p) {
  CPoly out{};
  base::check(datamunge_algorithms_poly_gcd_gf(a.data(), a.size(), b.data(), b.size(), p, &out));
  return take(out);
}
std::int64_t poly_evaluate_gf(const GFPoly& f, std::int64_t x, std::int64_t p) {
  std::int64_t out = 0;
  base::check(datamunge_algorithms_poly_evaluate_gf(f.data(), f.size(), x, p, &out));
  return out;
}
GFPoly poly_derivative_gf(const GFPoly& f, std::int64_t p) {
  CPoly out{};
  base::check(datamunge_algorithms_poly_derivative_gf(f.data(), f.size(), p, &out));
  return take(out);
}
bool poly_is_squarefree_gf(const GFPoly& f, std::int64_t p) {
  bool out = false;
  base::check(datamunge_algorithms_poly_is_squarefree_gf(f.data(), f.size(), p, &out));
  return out;
}
bool poly_is_irreducible_gf(const GFPoly& f, std::int64_t p) {
  bool out = false;
  base::check(datamunge_algorithms_poly_is_irreducible_gf(f.data(), f.size(), p, &out));
  return out;
}
std::string poly_string_gf(const GFPoly& f, std::int64_t p) {
  char* out        = nullptr;
  std::size_t size = 0;
  base::check(datamunge_algorithms_poly_string_gf(f.data(), f.size(), p, &out, &size));
  base::CBuffer<char> owned(out);
  return std::string(out, size);
}
std::vector<std::int64_t> chien_search(const GFPoly& f, std::int64_t p) {
  std::int64_t* roots = nullptr;
  std::size_t n       = 0;
  base::check(datamunge_algorithms_chien_search(f.data(), f.size(), p, &roots, &n));
  return take_roots(roots, n);
}
std::vector<std::int64_t> chien_search_with_options(const GFPoly& f, std::int64_t p, ChienOptions options) {
  const auto o        = copts(options);
  std::int64_t* roots = nullptr;
  std::size_t n       = 0;
  base::check(datamunge_algorithms_chien_search_with_options(f.data(), f.size(), p, &o, &roots, &n));
  return take_roots(roots, n);
}
ChienTrace chien_search_trace(const GFPoly& f, std::int64_t p, ChienOptions options) {
  const auto o = copts(options);
  datamunge_algorithms_ChienTrace c{};
  base::check(datamunge_algorithms_chien_search_trace(f.data(), f.size(), p, &o, &c));
  base::Handle<datamunge_algorithms_ChienTrace, datamunge_algorithms_ChienTrace_free> owned(&c);
  ChienTrace t;
  t.modulus           = c.modulus;
  t.input             = poly(c.input);
  t.path              = static_cast<ChienPath>(c.path);
  t.generator         = c.generator;
  t.generator_factors = values(c.generator_factors, c.generator_factor_count);
  t.generator_tests.reserve(c.generator_test_count);
  for (std::size_t i = 0; i < c.generator_test_count; ++i) {
    const auto& g = c.generator_tests[i];
    t.generator_tests.push_back({g.candidate, g.q, g.value});
  }
  t.multipliers  = poly(c.multipliers);
  t.zero_checked = c.zero_checked;
  t.zero_value   = c.zero_value;
  t.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    t.steps.push_back({s.exponent, s.point, poly(s.terms), s.value, s.root});
  }
  t.final_terms = poly(c.final_terms);
  t.final_point = c.final_point;
  t.roots       = values(c.roots, c.root_count);
  const auto& w = c.work;
  t.work        = {w.field_points,   w.generator_steps, w.generator_divisors, w.generator_tests, w.generator_products,
                   w.setup_products, w.term_products,   w.point_products,     w.sum_additions,   w.linear_products};
  return t;
}
std::vector<GFPoly> cantor_zassenhaus(const GFPoly& f, std::int64_t p, std::uint64_t seed) {
  CPoly* factors = nullptr;
  std::size_t n  = 0;
  base::check(datamunge_algorithms_cantor_zassenhaus(f.data(), f.size(), p, seed, &factors, &n));
  return take_factors(factors, n);
}
std::vector<GFPoly> cantor_zassenhaus_with_options(const GFPoly& f, std::int64_t p, CantorZassenhausOptions options) {
  const auto o   = copts(options);
  CPoly* factors = nullptr;
  std::size_t n  = 0;
  base::check(datamunge_algorithms_cantor_zassenhaus_with_options(f.data(), f.size(), p, &o, &factors, &n));
  return take_factors(factors, n);
}
CantorZassenhausTrace cantor_zassenhaus_trace(const GFPoly& f, std::int64_t p, CantorZassenhausOptions options) {
  const auto o = copts(options);
  datamunge_algorithms_CantorZassenhausTrace c{};
  base::check(datamunge_algorithms_cantor_zassenhaus_trace(f.data(), f.size(), p, &o, &c));
  base::Handle<datamunge_algorithms_CantorZassenhausTrace, datamunge_algorithms_CantorZassenhausTrace_free> owned(&c);
  CantorZassenhausTrace t;
  t.modulus             = c.modulus;
  t.leading_coefficient = c.leading_coefficient;
  t.input               = poly(c.input);
  t.monic_input         = poly(c.monic_input);
  t.squarefree_gcd      = poly(c.squarefree_gcd);
  t.residual            = poly(c.residual);
  t.factors.reserve(c.factor_count);
  for (std::size_t i = 0; i < c.factor_count; ++i) t.factors.push_back(poly(c.factors[i]));
  t.distinct_degree.reserve(c.distinct_degree_count);
  for (std::size_t i = 0; i < c.distinct_degree_count; ++i) {
    const auto& s = c.distinct_degree[i];
    t.distinct_degree.push_back(
        {s.degree, poly(s.remaining_before), poly(s.frobenius), poly(s.bucket), poly(s.remaining_after)});
  }
  t.equal_degree.reserve(c.equal_degree_count);
  for (std::size_t i = 0; i < c.equal_degree_count; ++i) {
    const auto& e = c.equal_degree[i];
    t.equal_degree.push_back({e.attempt, e.degree, poly(e.target), poly(e.candidate), poly(e.initial_gcd),
                              e.used_character, poly(e.character), poly(e.split_gcd), poly(e.quotient),
                              e.accepted});
  }
  t.options = {c.options.seed, c.options.max_random_trials, c.options.max_modular_products};
  const auto& w = c.work;
  t.work = {w.distinct_degree_steps, w.random_trials, w.random_words, w.modular_power_calls, w.modular_products,
            w.gcd_calls};
  return t;
}
} // namespace datamunge::algorithms
