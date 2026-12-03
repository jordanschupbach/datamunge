/// @file deutsch_jozsa.cpp
/// @brief C++ wrappers over the C Deutsch-Jozsa API (deutsch_jozsa.h).
#include <datamunge/algorithms/deutsch_jozsa.h>
#include <datamunge/algorithms/deutsch_jozsa.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief C oracle trampoline over a std::function (exceptions are carried by base::guard).
datamunge_status oracle(void* user, std::size_t x, int* out) {
  return base::guard([&] { *out = (*static_cast<const std::function<int(std::size_t)>*>(user))(x); });
}
/// @brief The trampoline, or null for an empty std::function.
datamunge_algorithms_DeutschJozsaOracle callback(const std::function<int(std::size_t)>& f) {
  return f ? &oracle : nullptr;
}
/// @brief Owned C++ state from a C amplitude array.
QuantumState state(const datamunge_algorithms_c128* s, std::size_t n) {
  QuantumState out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = {s[i].re, s[i].im};
  return out;
}
} // namespace
DeutschJozsaResult deutsch_jozsa(int n, const std::function<int(std::size_t)>& f) {
  datamunge_algorithms_DeutschJozsaResult r;
  base::check(datamunge_algorithms_deutsch_jozsa(n, callback(f), const_cast<void*>(static_cast<const void*>(&f)), &r));
  return {r.constant, r.prob_all_zero};
}
DeutschJozsaTrace deutsch_jozsa_trace(int n, const std::function<int(std::size_t)>& f, std::size_t max_basis_states) {
  datamunge_algorithms_DeutschJozsaTrace c{};
  base::check(datamunge_algorithms_deutsch_jozsa_trace(n, callback(f), const_cast<void*>(static_cast<const void*>(&f)),
                                                       max_basis_states, &c));
  struct Release {
    datamunge_algorithms_DeutschJozsaTrace* c;
    ~Release() { datamunge_algorithms_DeutschJozsaTrace_free(c); }
  } release{&c};
  DeutschJozsaTrace t;
  t.result = {c.result.constant, c.result.prob_all_zero};
  t.n      = c.n;
  t.truth_table.assign(c.truth_table, c.truth_table + c.size);
  t.before_oracle = state(c.before_oracle, c.size);
  t.after_oracle  = state(c.after_oracle, c.size);
  t.final_state   = state(c.final_state, c.size);
  t.ones          = c.ones;
  t.mean_phase    = c.mean_phase;
  t.promise       = static_cast<DeutschJozsaPromise>(c.promise);
  t.work = {c.work.oracle_applications, c.work.callback_calls, c.work.hadamard_gates, c.work.butterflies,
            c.work.phase_flips};
  return t;
}
DeutschJozsaClassicalResult deutsch_jozsa_classical(int n, const std::function<int(std::size_t)>& f) {
  datamunge_algorithms_DeutschJozsaClassicalResult r;
  base::check(
      datamunge_algorithms_deutsch_jozsa_classical(n, callback(f), const_cast<void*>(static_cast<const void*>(&f)), &r));
  return {r.constant, r.queries};
}
} // namespace datamunge::algorithms
