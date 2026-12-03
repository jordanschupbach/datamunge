/// @file siphash.cpp
/// @brief C++ wrappers over the C SipHash-2-4 producer with round capture (siphash.h).
#include <datamunge/algorithms/siphash.h>
#include <datamunge/algorithms/siphash.hpp>
#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <iterator>
/// @brief Canonical checked native producers and owned algorithm values.
namespace datamunge::algorithms {
namespace {
/// @brief Run the C producer and convert the owned result.
SipHashRun run(
    const std::array<std::uint8_t, 16>& key,
    const std::string&                  message,
    const SipHashOptions&               o,
    bool                                capture) {
  datamunge_algorithms_SipHashRun c{};
  base::check(datamunge_algorithms_siphash24_run(
      key.data(), base::text(message), {o.max_bytes, o.max_round_records}, capture ? 1 : 0, &c));
  struct Free {
    datamunge_algorithms_SipHashRun* r;
    ~Free() { datamunge_algorithms_SipHashRun_free(r); }
  } guard{&c};
  SipHashRun r;
  r.hash   = c.hash;
  r.blocks = c.blocks;
  r.rounds = c.rounds;
  r.history.reserve(c.history_size);
  for (std::size_t i = 0; i < c.history_size; ++i) {
    const auto&  h = c.history[i];
    SipHashRound e{h.block, h.finalization, h.round, {}, {}};
    std::copy(std::begin(h.before), std::end(h.before), e.before.begin());
    std::copy(std::begin(h.after), std::end(h.after), e.after.begin());
    r.history.push_back(e);
  }
  return r;
}
} // namespace
SipHashRun siphash24_run(
    const std::array<std::uint8_t, 16>& k,
    const std::string&                  m,
    const SipHashOptions&               o) {
  return run(k, m, o, false);
}
SipHashRun siphash24_trace(
    const std::array<std::uint8_t, 16>& k,
    const std::string&                  m,
    const SipHashOptions&               o) {
  return run(k, m, o, true);
}
std::uint64_t siphash24(const std::array<std::uint8_t, 16>& k, const std::string& m) {
  return datamunge_algorithms_siphash24(k.data(), base::text(m));
}
std::array<std::uint8_t, 16> siphash_example_key() {
  std::array<std::uint8_t, 16> k{};
  datamunge_algorithms_siphash_example_key(k.data());
  return k;
}
std::string siphash_example_message(std::size_t n) {
  if (n > 1000000)
    base::check(datamunge_algorithms_siphash_example_message(n, nullptr));
  std::string s(n, '\0');
  base::check(datamunge_algorithms_siphash_example_message(n, s.data()));
  return s;
}
std::vector<std::string> siphash_example_words() {
  std::vector<std::string> out;
  const auto               n = datamunge_algorithms_siphash_example_word_count();
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    out.emplace_back(datamunge_algorithms_siphash_example_word(i));
  return out;
}
std::vector<std::size_t> siphash_bucket_counts(
    const std::array<std::uint8_t, 16>& key,
    const std::vector<std::string>&     messages,
    std::size_t                         buckets) {
  if (!buckets || buckets > 1000000 || messages.size() > 1000000)
    base::check(datamunge_algorithms_siphash_bucket_counts(key.data(), nullptr, messages.size(), buckets, nullptr));
  std::vector<datamunge_text> views;
  views.reserve(messages.size());
  for (const auto& m : messages)
    views.push_back(base::text(m));
  std::vector<std::size_t> counts(buckets);
  base::check(datamunge_algorithms_siphash_bucket_counts(key.data(), views.data(), views.size(), buckets, counts.data()));
  return counts;
}
} // namespace datamunge::algorithms
