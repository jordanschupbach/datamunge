/// @file pollard_rho.cpp
/// @brief C++ wrappers over the C Brent rho producer (pollard_rho.h).
#include <datamunge/algorithms/pollard_rho.h>
#include <datamunge/algorithms/pollard_rho.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief The C options.
datamunge_algorithms_RhoFactorOptions c_options(const RhoFactorOptions& o) {
  return {o.max_evaluations, o.max_trace_records};
}
/// @brief Converts counters.
RhoFactorWork convert(const datamunge_algorithms_RhoFactorWork& w) {
  RhoFactorWork r;
  r.evaluations      = w.evaluations;
  r.batch_products   = w.batch_products;
  r.gcd_calls        = w.gcd_calls;
  r.attempts         = w.attempts;
  r.radius_doublings = w.radius_doublings;
  r.primality_calls  = w.primality_calls;
  r.peeled_twos      = w.peeled_twos;
  return r;
}
/// @brief Converts a history.
RhoFactorHistory convert(const datamunge_algorithms_RhoFactorHistory& h) {
  RhoFactorHistory r;
  r.evaluations.reserve(h.evaluation_count);
  for (std::size_t i = 0; i < h.evaluation_count; ++i) {
    const auto& e = h.evaluations[i];
    r.evaluations.push_back({e.modulus, e.constant, e.before, e.after, static_cast<RhoFactorPhase>(e.phase)});
  }
  r.gcds.reserve(h.gcd_count);
  for (std::size_t i = 0; i < h.gcd_count; ++i) {
    const auto& g = h.gcds[i];
    r.gcds.push_back({g.modulus, g.constant, g.x, g.y, g.product, g.divisor, g.steps, g.fallback});
  }
  r.splits.reserve(h.split_count);
  for (std::size_t i = 0; i < h.split_count; ++i)
    r.splits.push_back({h.splits[i].composite, h.splits[i].divisor});
  return r;
}
/// @brief Runs one C split.
RhoFactorTrace split(std::uint64_t n, const RhoFactorOptions& options, bool capture) {
  const auto                          co = c_options(options);
  datamunge_algorithms_RhoFactorTrace c{};
  base::check(datamunge_algorithms_pollard_rho_factor_trace(n, &co, capture, &c));
  base::Handle<datamunge_algorithms_RhoFactorTrace, datamunge_algorithms_RhoFactorTrace_free> owned(&c);
  RhoFactorTrace t;
  t.factor  = c.factor;
  t.work    = convert(c.work);
  t.history = convert(c.history);
  return t;
}
/// @brief Runs one C factorization.
FactorizationTrace complete(std::uint64_t n, const RhoFactorOptions& options, bool capture) {
  const auto                              co = c_options(options);
  datamunge_algorithms_FactorizationTrace c{};
  base::check(datamunge_algorithms_factorize_trace(n, &co, capture, &c));
  base::Handle<datamunge_algorithms_FactorizationTrace, datamunge_algorithms_FactorizationTrace_free> owned(&c);
  FactorizationTrace t;
  if (c.factor_count)
    t.factors.assign(c.factors, c.factors + c.factor_count);
  t.work    = convert(c.work);
  t.history = convert(c.history);
  return t;
}
} // namespace
std::uint64_t pollard_rho_factor(std::uint64_t n) {
  return split(n, {}, false).factor;
}
RhoFactorRun pollard_rho_factor_run(std::uint64_t n, RhoFactorOptions options) {
  auto t = split(n, options, false);
  return {t.factor, t.work};
}
RhoFactorTrace pollard_rho_factor_trace(std::uint64_t n, RhoFactorOptions options) {
  return split(n, options, true);
}
std::vector<std::uint64_t> factorize(std::uint64_t n) {
  return complete(n, {}, false).factors;
}
FactorizationRun factorize_run(std::uint64_t n, RhoFactorOptions options) {
  auto t = complete(n, options, false);
  return {std::move(t.factors), t.work};
}
FactorizationTrace factorize_trace(std::uint64_t n, RhoFactorOptions options) {
  return complete(n, options, true);
}
RhoPolynomialWalk rho_polynomial_walk(
    std::uint64_t n,
    std::uint64_t c,
    std::uint64_t start,
    std::size_t   count,
    std::uint64_t projection,
    std::size_t   cap) {
  datamunge_algorithms_RhoPolynomialWalk w{};
  base::check(datamunge_algorithms_rho_polynomial_walk(n, c, start, count, projection, cap, &w));
  base::Handle<datamunge_algorithms_RhoPolynomialWalk, datamunge_algorithms_RhoPolynomialWalk_free> owned(&w);
  RhoPolynomialWalk t;
  if (w.count) {
    t.states.assign(w.states, w.states + w.count);
    t.projected.assign(w.projected, w.projected + w.count);
  }
  t.repeated   = w.repeated;
  t.cycle_head = w.cycle_head;
  t.period     = w.period;
  return t;
}
} // namespace datamunge::algorithms
