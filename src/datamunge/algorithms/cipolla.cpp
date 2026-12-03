/// @file cipolla.cpp
/// @brief C++ wrappers over the C Cipolla API (cipolla.h).
#include <datamunge/algorithms/cipolla.h>
#include <datamunge/algorithms/cipolla.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief C options from the C++ record.
datamunge_algorithms_CipollaOptions to_c(const CipollaOptions& o) { return {o.max_candidates, o.max_extension_products}; }
/// @brief C++ result from the C record.
CipollaResult from_c(const datamunge_algorithms_CipollaResult& r) {
  return {r.exists, r.root, r.other_root, r.legacy_root};
}
/// @brief C++ pair from the C pair.
CipollaElement from_c(const datamunge_algorithms_CipollaElement& e) { return {e.x, e.y}; }
} // namespace
long long cipolla_sqrt(std::uint64_t n, std::uint64_t p) {
  long long out;
  base::check(datamunge_algorithms_cipolla_sqrt(n, p, &out));
  return out;
}
CipollaResult cipolla_sqrt_result(std::uint64_t n, std::uint64_t p, CipollaOptions options) {
  datamunge_algorithms_CipollaResult out;
  base::check(datamunge_algorithms_cipolla_sqrt_result(n, p, to_c(options), &out));
  return from_c(out);
}
CipollaTrace cipolla_sqrt_trace(std::uint64_t n, std::uint64_t p, CipollaOptions options) {
  datamunge_algorithms_CipollaTrace c{};
  base::check(datamunge_algorithms_cipolla_sqrt_trace(n, p, to_c(options), &c));
  struct Release {
    datamunge_algorithms_CipollaTrace* c;
    ~Release() { datamunge_algorithms_CipollaTrace_free(c); }
  } release{&c};
  CipollaTrace t;
  t.input_n       = c.input_n;
  t.normalized_n  = c.normalized_n;
  t.prime         = c.prime;
  t.path          = static_cast<CipollaPath>(c.path);
  t.result        = from_c(c.result);
  t.residue_euler = c.residue_euler;
  t.a             = c.a;
  t.w             = c.w;
  t.final_element = from_c(c.final_element);
  t.candidates.reserve(c.candidate_count);
  for (std::size_t i = 0; i < c.candidate_count; ++i)
    t.candidates.push_back({c.candidates[i].a, c.candidates[i].w, c.candidates[i].euler_value});
  t.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    t.steps.push_back({s.remaining_exponent, from_c(s.result_before), from_c(s.base_before), s.multiplied,
                       from_c(s.result_after), from_c(s.base_after)});
  }
  const auto& w = c.work;
  t.work = {w.primality_checks,          w.residue_power_products,    w.candidate_tests,
            w.candidate_squares,         w.candidate_power_products,  w.extension_result_products,
            w.extension_base_squares,    w.extension_scalar_products, w.verification_products};
  return t;
}
bool cipolla_root_satisfies(std::uint64_t n, std::uint64_t p, std::uint64_t root) {
  bool out;
  base::check(datamunge_algorithms_cipolla_root_satisfies(n, p, root, &out));
  return out;
}
} // namespace datamunge::algorithms
