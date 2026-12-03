/// @file rc4.cpp
/// @brief C++ wrappers over the C RC4 schedule/step producer and bias-study generator (rc4.h).
#include <datamunge/algorithms/rc4.hpp>
#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <cstring>
#include <iterator>
/// @brief Canonical historical byte-cipher implementation.
namespace datamunge::algorithms {
namespace {
Rc4KsaStep from_c(const datamunge_algorithms_Rc4KsaStep& r) {
  return {r.i, r.j_before, r.j_after, r.key_byte, r.left_before, r.right_before};
}
Rc4Step from_c(const datamunge_algorithms_Rc4Step& r) {
  return {r.i_before, r.j_before, r.i_after, r.j_after, r.left_before, r.right_before, r.output_index, r.output};
}
Rc4State from_c(const datamunge_algorithms_Rc4State& r) {
  Rc4State s;
  std::memcpy(s.permutation.data(), r.permutation, 256);
  s.i = r.i;
  s.j = r.j;
  return s;
}
} // namespace
Rc4::Rc4(const std::string& key, std::vector<Rc4KsaStep>* scheduling) {
  datamunge_algorithms_Rc4KsaStep records[256];
  base::check(datamunge_algorithms_Rc4_init(&c_, base::text(key), scheduling ? records : nullptr));
  if (scheduling)
    for (const auto& r : records)
      scheduling->push_back(from_c(r));
}
Rc4Step Rc4::next_step() {
  return from_c(datamunge_algorithms_Rc4_next_step(&c_));
}
std::uint8_t Rc4::next() {
  return datamunge_algorithms_Rc4_next(&c_);
}
Rc4State Rc4::state() const {
  return from_c(datamunge_algorithms_Rc4_state(&c_));
}
Rc4Trace rc4_trace(const std::string& key, std::size_t n, const Rc4Options& o) {
  datamunge_algorithms_Rc4Trace c{};
  base::check(datamunge_algorithms_rc4_trace(base::text(key), n, {o.max_bytes, o.max_trace_entries}, &c));
  struct Free {
    datamunge_algorithms_Rc4Trace* t;
    ~Free() { datamunge_algorithms_Rc4Trace_free(t); }
  } guard{&c};
  Rc4Trace t;
  t.scheduled = from_c(c.scheduled);
  t.final     = from_c(c.final_state);
  t.scheduling.reserve(256);
  for (const auto& r : c.scheduling)
    t.scheduling.push_back(from_c(r));
  t.steps.reserve(c.size);
  for (std::size_t i = 0; i < c.size; ++i)
    t.steps.push_back(from_c(c.steps[i]));
  t.bytes.assign(c.bytes, c.bytes + c.size);
  return t;
}
std::vector<std::uint8_t> rc4_keystream(const std::string& key, std::size_t n) {
  if (key.empty() || n > 1000000) {
    base::check(datamunge_algorithms_rc4_keystream(base::text(key), n, nullptr));
  }
  std::vector<std::uint8_t> out(n);
  base::check(datamunge_algorithms_rc4_keystream(base::text(key), n, out.data()));
  return out;
}
std::string rc4_encrypt(const std::string& key, const std::string& data) {
  if (key.empty() || data.size() > 1000000) {
    base::check(datamunge_algorithms_rc4_encrypt(base::text(key), base::text(data), nullptr));
  }
  std::string out(data.size(), '\0');
  base::check(datamunge_algorithms_rc4_encrypt(base::text(key), base::text(data), out.data()));
  return out;
}
Rc4BiasStudy rc4_second_byte_study(std::size_t count, std::size_t max_keys) {
  datamunge_algorithms_Rc4BiasStudy c;
  base::check(datamunge_algorithms_rc4_second_byte_study(count, max_keys, &c));
  Rc4BiasStudy out;
  std::copy(std::begin(c.counts), std::end(c.counts), out.counts.begin());
  std::copy(std::begin(c.groups), std::end(c.groups), out.groups.begin());
  out.keys        = c.keys;
  out.unique_keys = c.unique_keys;
  return out;
}
} // namespace datamunge::algorithms
