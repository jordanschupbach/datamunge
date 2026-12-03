/// @file aks.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/aks.h).

#include <datamunge/algorithms/aks.h>
#include <datamunge/algorithms/aks.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {

std::uint64_t multiplicative_order(std::uint64_t n, std::uint64_t r) {
  std::uint64_t out = 0;
  base::check(datamunge_algorithms_multiplicative_order(n, r, &out));
  return out;
}

std::uint64_t euler_totient(std::uint64_t n) { return datamunge_algorithms_euler_totient(n); }

std::pair<std::uint64_t, int> perfect_power(std::uint64_t n) {
  std::uint64_t b = 0;
  int e = 0;
  datamunge_algorithms_perfect_power(n, &b, &e);
  return {b, e};
}

std::uint64_t aks_r(std::uint64_t n) {
  std::uint64_t out = 0;
  base::check(datamunge_algorithms_aks_r(n, &out));
  return out;
}

std::vector<std::uint64_t> aks_power(std::uint64_t a, std::uint64_t n, std::uint64_t r) {
  std::uint64_t* out = nullptr;
  base::check(datamunge_algorithms_aks_power(a, n, r, &out));
  base::CBuffer<std::uint64_t> owned(out);
  return std::vector<std::uint64_t>(out, out + r);
}

bool aks_congruence_holds(std::uint64_t n, std::uint64_t r, std::uint64_t a) {
  bool out = false;
  base::check(datamunge_algorithms_aks_congruence_holds(n, r, a, &out));
  return out;
}

AksTrace aks_trace(std::uint64_t n, bool check_congruences) {
  datamunge_algorithms_AksTrace c{};
  base::check(datamunge_algorithms_aks_trace(n, check_congruences, &c));
  AksTrace t;
  t.n = c.n;
  t.is_prime = c.is_prime;
  t.decided_by = c.decided_by;
  t.power_base = c.power_base;
  t.power_exponent = c.power_exponent;
  t.r = c.r;
  t.order = c.order;
  t.factor = c.factor;
  t.a_max = c.a_max;
  t.congruences_checked = c.congruences_checked;
  t.witness_a = c.witness_a;
  return t;
}

} // namespace datamunge::algorithms
