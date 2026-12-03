/// @file discrete_log.cpp
/// @brief C++ wrappers over the C discrete-logarithm API (discrete_log.h).
#include <datamunge/algorithms/discrete_log.h>
#include <datamunge/algorithms/discrete_log.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief C policies from the C++ record.
datamunge_algorithms_DiscreteLogOptions to_c(const DiscreteLogOptions& o) {
  return {o.max_operations, o.max_trace_records, o.max_attempts};
}
/// @brief C++ work counts from the C record.
DiscreteLogWork from_c(const datamunge_algorithms_DiscreteLogWork& w) {
  return {w.operations,      w.primality_calls, w.power_calls, w.inverse_calls, w.modular_products, w.factor_trials,
          w.small_log_tests, w.attempts,        w.walk_updates, w.collisions,   w.candidate_tests};
}
/// @brief C++ run from the C record.
DiscreteLogRun from_c(const datamunge_algorithms_DiscreteLogRun& r) { return {r.exponent, r.found, from_c(r.work)}; }
/// @brief C++ cursor from the C record.
RhoLogState from_c(const datamunge_algorithms_RhoLogState& s) { return {s.value, s.a, s.b}; }
/// @brief C++ step records from a C array.
std::vector<RhoLogStep> steps_from_c(const datamunge_algorithms_RhoLogStep* s, std::size_t n) {
  std::vector<RhoLogStep> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    out.push_back({s[i].attempt, s[i].iteration, s[i].hare, s[i].branch, from_c(s[i].before), from_c(s[i].after)});
  return out;
}
/// @brief Releases a C record on scope exit.
template <class T, void (*Free)(T*)>
struct Release {
  T* p; ///< The record.
  ~Release() { Free(p); }
};
} // namespace
long long pollard_rho_log(std::uint64_t g, std::uint64_t h, std::uint64_t p, std::uint64_t order) {
  long long out;
  base::check(datamunge_algorithms_pollard_rho_log(g, h, p, order, &out));
  return out;
}
DiscreteLogRun pollard_rho_log_run(std::uint64_t g, std::uint64_t h, std::uint64_t p, std::uint64_t order,
                                   DiscreteLogOptions o) {
  datamunge_algorithms_DiscreteLogRun out;
  base::check(datamunge_algorithms_pollard_rho_log_run(g, h, p, order, to_c(o), &out));
  return from_c(out);
}
RhoLogTrace pollard_rho_log_trace(std::uint64_t g, std::uint64_t h, std::uint64_t p, std::uint64_t order,
                                  DiscreteLogOptions o) {
  datamunge_algorithms_RhoLogTrace c{};
  base::check(datamunge_algorithms_pollard_rho_log_trace(g, h, p, order, to_c(o), &c));
  Release<datamunge_algorithms_RhoLogTrace, datamunge_algorithms_RhoLogTrace_free> release{&c};
  RhoLogTrace t;
  t.run   = from_c(c.run);
  t.steps = steps_from_c(c.steps, c.step_count);
  t.collisions.reserve(c.collision_count);
  for (std::size_t i = 0; i < c.collision_count; ++i) {
    const auto& k = c.collisions[i];
    t.collisions.push_back({k.attempt, k.iteration, from_c(k.tortoise), from_c(k.hare), k.numerator, k.denominator,
                            k.gcd, k.reduced_modulus, k.compatible, k.resolved});
  }
  return t;
}
long long pohlig_hellman_log(std::uint64_t g, std::uint64_t h, std::uint64_t p, std::uint64_t order) {
  long long out;
  base::check(datamunge_algorithms_pohlig_hellman_log(g, h, p, order, &out));
  return out;
}
DiscreteLogRun pohlig_hellman_run(std::uint64_t g, std::uint64_t h, std::uint64_t p, std::uint64_t order,
                                  DiscreteLogOptions o) {
  datamunge_algorithms_DiscreteLogRun out;
  base::check(datamunge_algorithms_pohlig_hellman_run(g, h, p, order, to_c(o), &out));
  return from_c(out);
}
PohligHellmanTrace pohlig_hellman_trace(std::uint64_t g, std::uint64_t h, std::uint64_t p, std::uint64_t order,
                                        DiscreteLogOptions o) {
  datamunge_algorithms_PohligHellmanTrace c{};
  base::check(datamunge_algorithms_pohlig_hellman_trace(g, h, p, order, to_c(o), &c));
  Release<datamunge_algorithms_PohligHellmanTrace, datamunge_algorithms_PohligHellmanTrace_free> release{&c};
  PohligHellmanTrace t;
  t.run = from_c(c.run);
  t.factors.reserve(c.factor_count);
  for (std::size_t i = 0; i < c.factor_count; ++i)
    t.factors.push_back({c.factors[i].prime, c.factors[i].exponent, c.factors[i].power});
  t.digits.reserve(c.digit_count);
  for (std::size_t i = 0; i < c.digit_count; ++i) {
    const auto& d = c.digits[i];
    t.digits.push_back({d.prime, d.index, d.prefix_power, d.before, d.target, d.digit, d.candidate_tests, d.after});
  }
  t.merges.reserve(c.merge_count);
  for (std::size_t i = 0; i < c.merge_count; ++i) {
    const auto& m = c.merges[i];
    t.merges.push_back({m.modulus, m.residue, m.previous_value, m.previous_modulus, m.after, m.combined_modulus});
  }
  return t;
}
RhoLogCollisionWalk pollard_rho_log_first_collision(std::uint64_t g, std::uint64_t h, std::uint64_t p,
                                                    std::uint64_t order, std::uint64_t a, std::uint64_t b,
                                                    std::size_t cap, DiscreteLogOptions o) {
  datamunge_algorithms_RhoLogCollisionWalk c{};
  base::check(datamunge_algorithms_pollard_rho_log_first_collision(g, h, p, order, a, b, cap, to_c(o), &c));
  Release<datamunge_algorithms_RhoLogCollisionWalk, datamunge_algorithms_RhoLogCollisionWalk_free> release{&c};
  RhoLogCollisionWalk t;
  t.collided   = c.collided;
  t.iterations = c.iterations;
  t.tortoise   = from_c(c.tortoise);
  t.hare       = from_c(c.hare);
  t.work       = from_c(c.work);
  t.steps      = steps_from_c(c.steps, c.step_count);
  return t;
}
std::vector<RhoLogCollisionStudy> pollard_rho_log_collision_study() {
  datamunge_algorithms_RhoLogCollisionStudy rows[DATAMUNGE_ALGORITHMS_RHO_LOG_STUDY_ROWS];
  base::check(datamunge_algorithms_pollard_rho_log_collision_study(rows));
  std::vector<RhoLogCollisionStudy> out;
  out.reserve(DATAMUNGE_ALGORITHMS_RHO_LOG_STUDY_ROWS);
  for (const auto& r : rows)
    out.push_back({r.prime, r.base, r.declared_order, r.trials, r.collided, r.mean_iterations, r.mean_legacy_index});
  return out;
}
} // namespace datamunge::algorithms
