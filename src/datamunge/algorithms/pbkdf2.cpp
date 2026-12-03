/// @file pbkdf2.cpp
/// @brief PBKDF2-HMAC-SHA-256 (wrapper over datamunge/algorithms/pbkdf2.h).
#include <datamunge/algorithms/pbkdf2.h>
#include <datamunge/algorithms/pbkdf2.hpp>
#include <algorithm>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Run the C producer and convert its result.
Pbkdf2Run derive(
    const std::string& p,
    const std::string& s,
    std::uint32_t      c,
    std::size_t        len,
    Pbkdf2Options      o,
    bool               trace) {
  const datamunge_algorithms_Pbkdf2Options co{o.max_hmac_calls, o.max_trace_entries};
  datamunge_algorithms_Pbkdf2Run           cr{};
  base::check(datamunge_algorithms_pbkdf2_hmac_sha256_run(
      p.data(), p.size(), s.data(), s.size(), c, len, &co, trace, &cr));
  base::Handle<datamunge_algorithms_Pbkdf2Run, datamunge_algorithms_Pbkdf2Run_free> owned(&cr);
  Pbkdf2Run r;
  r.key.assign(cr.key, cr.key + cr.key_size);
  r.hmac_calls = cr.hmac_calls;
  r.steps.reserve(cr.step_count);
  for (std::size_t i = 0; i < cr.step_count; ++i) {
    Pbkdf2Step st{cr.steps[i].block, cr.steps[i].round, {}, {}};
    std::copy(cr.steps[i].u, cr.steps[i].u + 32, st.u.begin());
    std::copy(cr.steps[i].accumulator, cr.steps[i].accumulator + 32, st.accumulator.begin());
    r.steps.push_back(st);
  }
  return r;
}
} // namespace
Pbkdf2Run pbkdf2_hmac_sha256_run(
    const std::string& p,
    const std::string& s,
    std::uint32_t      c,
    std::size_t        n,
    Pbkdf2Options      o) {
  return derive(p, s, c, n, o, false);
}
Pbkdf2Run pbkdf2_hmac_sha256_trace(
    const std::string& p,
    const std::string& s,
    std::uint32_t      c,
    std::size_t        n,
    Pbkdf2Options      o) {
  return derive(p, s, c, n, o, true);
}
std::vector<std::uint8_t>
pbkdf2_hmac_sha256(const std::string& p, const std::string& s, std::uint32_t c, std::size_t n) {
  return derive(p, s, c, n, {}, false).key;
}
std::string
pbkdf2_hmac_sha256_hex(const std::string& p, const std::string& s, std::uint32_t c, std::size_t n) {
  char* out = nullptr;
  base::check(datamunge_algorithms_pbkdf2_hmac_sha256_hex(p.data(), p.size(), s.data(), s.size(), c, n, &out));
  base::CBuffer<char> owned(out);
  return std::string(out);
}
} // namespace datamunge::algorithms
