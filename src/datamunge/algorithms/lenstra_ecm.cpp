/// @file lenstra_ecm.cpp
/// @brief C++ API over the C ECM kernels (datamunge/algorithms/lenstra_ecm.h).
#include <datamunge/algorithms/lenstra_ecm.h>
#include <datamunge/algorithms/lenstra_ecm.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts a C++ point.
/// @param p The point.
/// @return The C point.
datamunge_algorithms_ECMPoint to_c(const ECMPoint& p) {
  return {p.x, p.y, p.infinity};
}
/// @brief Converts a C point.
/// @param p The C point.
/// @return The C++ point.
ECMPoint from_c(const datamunge_algorithms_ECMPoint& p) {
  return {p.x, p.y, p.infinity};
}
/// @brief Converts a C addition.
/// @param e The C addition.
/// @return The C++ addition.
ECMAddition from_c(const datamunge_algorithms_ECMAddition& e) {
  ECMAddition out;
  out.curve       = e.curve;
  out.left        = from_c(e.left);
  out.right       = from_c(e.right);
  out.numerator   = e.numerator;
  out.denominator = e.denominator;
  out.gcd         = e.gcd;
  out.slope       = e.slope;
  out.evaluated   = e.evaluated;
  out.inverted    = e.inverted;
  out.factor      = e.factor;
  out.result      = from_c(e.result);
  return out;
}
/// @brief Converts a C analysis.
/// @param a The C analysis.
/// @return The C++ analysis.
ECMAnalysis from_c(const datamunge_algorithms_ECMAnalysis& a) {
  ECMAnalysis out;
  out.n       = a.n;
  out.seed    = a.seed;
  out.options = {a.options.bound, a.options.max_curves};
  out.factor  = a.factor;
  out.proper  = a.proper;
  const auto& w = a.work;
  out.work = {w.trial_divisions, w.curves, w.discriminant_gcds, w.singular_curves, w.multiplications, w.additions,
              w.denominator_gcds, w.inversions};
  return out;
}
} // namespace
ECMAddition
ecm_add(std::uint64_t n, std::uint64_t a, std::uint64_t b, ECMPoint left, ECMPoint right) {
  datamunge_algorithms_ECMAddition e{};
  base::check(datamunge_algorithms_ecm_add(n, a, b, to_c(left), to_c(right), &e));
  return from_c(e);
}
std::uint64_t lenstra_ecm(std::uint64_t n, std::uint64_t seed) {
  return lenstra_ecm_analyze(n, seed).factor;
}
ECMAnalysis lenstra_ecm_analyze(std::uint64_t n, std::uint64_t seed, ECMOptions options) {
  datamunge_algorithms_ECMAnalysis a{};
  base::check(datamunge_algorithms_lenstra_ecm_analyze(n, seed, {options.bound, options.max_curves}, &a));
  return from_c(a);
}
ECMTrace lenstra_ecm_trace(
    std::uint64_t n,
    std::uint64_t seed,
    ECMOptions    options,
    std::size_t   max_entries) {
  datamunge_algorithms_ECMTrace t{};
  base::check(
      datamunge_algorithms_lenstra_ecm_trace(n, seed, {options.bound, options.max_curves}, max_entries, &t));
  struct Owner {
    datamunge_algorithms_ECMTrace* p;
    ~Owner() { datamunge_algorithms_ECMTrace_free(p); }
  } owner{&t};
  ECMTrace out;
  out.analysis = from_c(t.analysis);
  out.prime_powers.assign(t.prime_powers, t.prime_powers + t.prime_power_count);
  out.curves.reserve(t.curve_count);
  for (std::size_t i = 0; i < t.curve_count; ++i) {
    const auto& c = t.curves[i];
    out.curves.push_back({c.index, from_c(c.initial), c.a, c.b, c.discriminant_gcd, c.factor, from_c(c.final)});
  }
  out.denominators.reserve(t.denominator_count);
  for (std::size_t i = 0; i < t.denominator_count; ++i)
    out.denominators.push_back(from_c(t.denominators[i]));
  out.captured_entries = t.captured_entries;
  return out;
}
ECMHasseStudy ecm_hasse_smoothness(std::uint32_t prime, std::uint32_t bound) {
  datamunge_algorithms_ECMHasseStudy s{};
  base::check(datamunge_algorithms_ecm_hasse_smoothness(prime, bound, &s));
  return {s.prime, s.bound, s.lower, s.upper, s.smooth, s.total};
}
} // namespace datamunge::algorithms
