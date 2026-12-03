/// @file sha256.cpp
/// @brief C++ wrappers over the C SHA-1 API (sha256.h).
#include <algorithm>
#include <datamunge/algorithms/sha256.h>
#include <datamunge/algorithms/sha256.hpp>
#include <datamunge/base/bridge.hpp>
#include <istream>
#include <stdexcept>
namespace datamunge::algorithms {
namespace {
using CRun = datamunge_algorithms_SHA256Run;
datamunge_algorithms_SHAOptions copt(const SHAOptions& o) {
  return {o.max_bytes, o.max_trace_entries};
}
SHA256Run produce(const std::string& m, const SHAOptions& o, bool capture) {
  const auto co = copt(o);
  CRun       c{};
  base::check(
      capture ? datamunge_algorithms_sha256_trace(m.data(), m.size(), &co, &c)
              : datamunge_algorithms_sha256_run(m.data(), m.size(), &co, &c));
  base::Handle<CRun, datamunge_algorithms_SHA256Run_free> owned(&c);
  SHA256Run r;
  std::copy(c.digest, c.digest + 32, r.digest.begin());
  r.message_bytes       = c.message_bytes;
  r.padded_bytes        = c.padded_bytes;
  r.compression_blocks  = c.compression_blocks;
  r.schedule_expansions = c.schedule_expansions;
  r.rounds              = c.rounds;
  r.blocks.reserve(c.block_count);
  for (std::size_t i = 0; i < c.block_count; ++i) {
    const auto& cb = c.blocks[i];
    SHA256Block   b;
    b.offset = cb.offset;
    std::copy(cb.schedule, cb.schedule + 64, b.schedule.begin());
    std::copy(cb.before, cb.before + 8, b.before.begin());
    std::copy(cb.after, cb.after + 8, b.after.begin());
    b.rounds.resize(64);
    for (std::size_t k = 0; k < 64; ++k) {
      b.rounds[k].index = cb.rounds[k].index;
      b.rounds[k].word  = cb.rounds[k].word;
      std::copy(cb.rounds[k].before, cb.rounds[k].before + 8, b.rounds[k].before.begin());
      std::copy(cb.rounds[k].after, cb.rounds[k].after + 8, b.rounds[k].after.begin());
    }
    r.blocks.push_back(std::move(b));
  }
  return r;
}
} // namespace
SHA256Run sha256_run(const std::string& m, const SHAOptions& o) {
  return produce(m, o, false);
}
SHA256Run sha256_trace(const std::string& m, const SHAOptions& o) {
  return produce(m, o, true);
}
std::array<std::uint8_t, 32> sha256(const std::string& m) {
  std::array<std::uint8_t, 32> out{};
  base::check(datamunge_algorithms_sha256(m.data(), m.size(), out.data()));
  return out;
}
std::string sha256_hex(const std::string& m) {
  char out[65];
  base::check(datamunge_algorithms_sha256_hex(m.data(), m.size(), out));
  return std::string(out, 64);
}
std::string sha256_stream_hex(std::istream& stream, std::size_t bytes) {
  auto read = [](void* user, std::size_t, char* buffer, std::size_t count) -> datamunge_status {
    return base::guard([&] {
      auto& in = *static_cast<std::istream*>(user);
      if (!in.read(buffer, static_cast<std::streamsize>(count)))
        throw std::runtime_error("sha256: incomplete input stream");
    });
  };
  char out[65];
  base::check(datamunge_algorithms_sha256_stream_hex(bytes, read, &stream, out));
  return std::string(out, 64);
}
HashAvalanche sha256_avalanche(const std::string& m, std::size_t cap, const SHAOptions& o) {
  const auto                         co = copt(o);
  datamunge_algorithms_HashAvalanche c{};
  base::check(datamunge_algorithms_sha256_avalanche(m.data(), m.size(), cap, &co, &c));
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
