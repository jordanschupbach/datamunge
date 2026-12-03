/// @file sha1.cpp
/// @brief C++ wrappers over the C SHA-1 API (sha1.h).
#include <algorithm>
#include <datamunge/algorithms/sha1.h>
#include <datamunge/algorithms/sha1.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
using CRun = datamunge_algorithms_SHA1Run;
datamunge_algorithms_SHAOptions copt(const SHAOptions& o) {
  return {o.max_bytes, o.max_trace_entries};
}
SHA1Run produce(const std::string& m, const SHAOptions& o, bool capture) {
  const auto co = copt(o);
  CRun       c{};
  base::check(
      capture ? datamunge_algorithms_sha1_trace(m.data(), m.size(), &co, &c)
              : datamunge_algorithms_sha1_run(m.data(), m.size(), &co, &c));
  base::Handle<CRun, datamunge_algorithms_SHA1Run_free> owned(&c);
  SHA1Run r;
  std::copy(c.digest, c.digest + 20, r.digest.begin());
  r.message_bytes       = c.message_bytes;
  r.padded_bytes        = c.padded_bytes;
  r.compression_blocks  = c.compression_blocks;
  r.schedule_expansions = c.schedule_expansions;
  r.rounds              = c.rounds;
  r.blocks.reserve(c.block_count);
  for (std::size_t i = 0; i < c.block_count; ++i) {
    const auto& cb = c.blocks[i];
    SHA1Block   b;
    b.offset = cb.offset;
    std::copy(cb.schedule, cb.schedule + 80, b.schedule.begin());
    std::copy(cb.before, cb.before + 5, b.before.begin());
    std::copy(cb.after, cb.after + 5, b.after.begin());
    b.rounds.resize(80);
    for (std::size_t k = 0; k < 80; ++k) {
      b.rounds[k].index = cb.rounds[k].index;
      b.rounds[k].word  = cb.rounds[k].word;
      std::copy(cb.rounds[k].before, cb.rounds[k].before + 5, b.rounds[k].before.begin());
      std::copy(cb.rounds[k].after, cb.rounds[k].after + 5, b.rounds[k].after.begin());
    }
    r.blocks.push_back(std::move(b));
  }
  return r;
}
} // namespace
SHA1Run sha1_run(const std::string& m, const SHAOptions& o) {
  return produce(m, o, false);
}
SHA1Run sha1_trace(const std::string& m, const SHAOptions& o) {
  return produce(m, o, true);
}
std::array<std::uint8_t, 20> sha1(const std::string& m) {
  std::array<std::uint8_t, 20> out{};
  base::check(datamunge_algorithms_sha1(m.data(), m.size(), out.data()));
  return out;
}
std::string sha1_hex(const std::string& m) {
  char out[41];
  base::check(datamunge_algorithms_sha1_hex(m.data(), m.size(), out));
  return std::string(out, 40);
}
HashAvalanche sha1_avalanche(const std::string& m, std::size_t cap, const SHAOptions& o) {
  const auto                         co = copt(o);
  datamunge_algorithms_HashAvalanche c{};
  base::check(datamunge_algorithms_sha1_avalanche(m.data(), m.size(), cap, &co, &c));
  base::Handle<datamunge_algorithms_HashAvalanche, datamunge_algorithms_HashAvalanche_free> owned(&c);
  HashAvalanche out;
  out.baseline_hex       = c.baseline_hex;
  out.changed_bits       = std::vector<std::size_t>(c.changed_bits, c.changed_bits + c.changed_bits_size);
  out.histogram          = std::vector<std::size_t>(c.histogram, c.histogram + c.histogram_size);
  out.mean               = c.mean;
  out.hash_calls         = c.hash_calls;
  out.compression_blocks = c.compression_blocks;
  return out;
}
} // namespace datamunge::algorithms
