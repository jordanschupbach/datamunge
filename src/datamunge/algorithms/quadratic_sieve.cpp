/// @file quadratic_sieve.cpp
/// @brief C++ wrappers over the C quadratic sieve (datamunge/algorithms/quadratic_sieve.h).
#include <datamunge/algorithms/quadratic_sieve.h>
#include <datamunge/algorithms/quadratic_sieve.hpp>
#include <datamunge/base/bridge.hpp>

/// @brief Canonical integer factorization implementation.
namespace datamunge::algorithms {

/// @brief Private conversions between the C and C++ records.
namespace {

/// @brief C view of the C++ options.
datamunge_algorithms_QuadraticSieveOptions c_options(const QuadraticSieveOptions& o) {
  return {o.factor_base_bound, o.window_size, o.max_windows, o.max_sieve_values, o.max_trace_entries};
}

/// @brief Run the C producer and copy its owned result.
/// @param n Integer at least two.
/// @param o Policies.
/// @param capture Whether to retain relations and dependencies.
/// @return Owned C++ result.
QuadraticSieveResult solve(std::uint64_t n, const QuadraticSieveOptions& o, bool capture) {
  const auto co = c_options(o);
  datamunge_algorithms_QuadraticSieveResult c{};
  base::check(capture ? datamunge_algorithms_quadratic_sieve_trace(n, &co, &c)
                      : datamunge_algorithms_quadratic_sieve_run(n, &co, &c));
  struct Guard {
    datamunge_algorithms_QuadraticSieveResult* r;
    ~Guard() { datamunge_algorithms_QuadraticSieveResult_free(r); }
  } guard{&c};
  QuadraticSieveResult r;
  r.factor = c.factor;
  r.found = c.found;
  r.factor_base.assign(c.factor_base, c.factor_base + c.factor_base_size);
  r.relations.reserve(c.relation_count);
  for (std::size_t i = 0; i < c.relation_count; ++i) {
    const auto& cr = c.relations[i];
    QuadraticSieveRelation rel;
    rel.x = cr.x;
    rel.exponents.assign(cr.exponents, cr.exponents + cr.exponent_count);
    rel.pivot_column = cr.pivot_column;
    r.relations.push_back(std::move(rel));
  }
  r.dependencies.reserve(c.dependency_count);
  for (std::size_t i = 0; i < c.dependency_count; ++i) {
    const auto& cd = c.dependencies[i];
    QuadraticSieveDependency dep;
    dep.members.assign(cd.members, cd.members + cd.member_count);
    dep.X = cd.X;
    dep.Y = cd.Y;
    dep.gcd = cd.gcd;
    r.dependencies.push_back(std::move(dep));
  }
  r.windows = c.windows;
  r.sieve_values = c.sieve_values;
  r.smooth_relations = c.smooth_relations;
  r.divisions = c.divisions;
  r.xor_words = c.xor_words;
  r.dependency_tests = c.dependency_tests;
  return r;
}

} // namespace
QuadraticSieveResult quadratic_sieve_run(std::uint64_t n, const QuadraticSieveOptions& o) {
  return solve(n, o, false);
}
QuadraticSieveResult quadratic_sieve_trace(std::uint64_t n, const QuadraticSieveOptions& o) {
  return solve(n, o, true);
}
std::uint64_t quadratic_sieve(std::uint64_t n) {
  std::uint64_t out = 0;
  base::check(datamunge_algorithms_quadratic_sieve(n, &out));
  return out;
}
} // namespace datamunge::algorithms
