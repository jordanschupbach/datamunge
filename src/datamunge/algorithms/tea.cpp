/// @file tea.cpp
/// @brief C++ wrapper over the C TEA cycles (tea.h).
#include <datamunge/algorithms/tea.h>
#include <datamunge/algorithms/tea.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Convert a C run (fixed-size record) to the C++ result.
TEARun convert(const datamunge_algorithms_TEARun& c) {
  TEARun r;
  r.value        = {c.value[0], c.value[1]};
  r.decrypting   = c.decrypting;
  r.cycles       = c.cycles;
  r.half_updates = c.half_updates;
  r.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    r.steps.push_back({s.cycle, s.sum, {s.before[0], s.before[1]}, s.first_updated, {s.after[0], s.after[1]}});
  }
  return r;
}
/// @brief Run one C entry point on a copy of the block.
template <class Fn>
TEARun call(Fn fn, std::array<std::uint32_t, 2> v, const std::array<std::uint32_t, 4>& k) {
  datamunge_algorithms_TEARun c;
  fn(v.data(), k.data(), &c);
  return convert(c);
}
} // namespace
TEARun tea_encrypt_run(std::array<std::uint32_t, 2> v, const std::array<std::uint32_t, 4>& k) {
  return call(datamunge_algorithms_tea_encrypt_run, v, k);
}
TEARun tea_encrypt_trace(std::array<std::uint32_t, 2> v, const std::array<std::uint32_t, 4>& k) {
  return call(datamunge_algorithms_tea_encrypt_trace, v, k);
}
TEARun tea_decrypt_run(std::array<std::uint32_t, 2> v, const std::array<std::uint32_t, 4>& k) {
  return call(datamunge_algorithms_tea_decrypt_run, v, k);
}
TEARun tea_decrypt_trace(std::array<std::uint32_t, 2> v, const std::array<std::uint32_t, 4>& k) {
  return call(datamunge_algorithms_tea_decrypt_trace, v, k);
}
std::array<std::uint32_t, 2> tea_encrypt(
    std::array<std::uint32_t, 2>        v,
    const std::array<std::uint32_t, 4>& k) {
  std::array<std::uint32_t, 2> out{};
  datamunge_algorithms_tea_encrypt(v.data(), k.data(), out.data());
  return out;
}
std::array<std::uint32_t, 2> tea_decrypt(
    std::array<std::uint32_t, 2>        v,
    const std::array<std::uint32_t, 4>& k) {
  std::array<std::uint32_t, 2> out{};
  datamunge_algorithms_tea_decrypt(v.data(), k.data(), out.data());
  return out;
}
} // namespace datamunge::algorithms
