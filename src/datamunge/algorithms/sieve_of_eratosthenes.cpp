/// @file sieve_of_eratosthenes.cpp
/// @brief C++ wrappers over the C overflow-safe marking producer (sieve_of_eratosthenes.h).
#include <datamunge/algorithms/sieve_of_eratosthenes.h>
#include <datamunge/algorithms/sieve_of_eratosthenes.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical checked native producers and owned algorithm values.
namespace datamunge::algorithms {
namespace {
/// @brief Run the C producer and convert the owned result.
PrimeSieveRun run(std::uint64_t n, const PrimeSieveOptions& o, bool capture) {
  datamunge_algorithms_PrimeSieveRun c{};
  base::check(datamunge_algorithms_prime_sieve_run(n, {o.max_n, o.max_strikes, o.max_records}, capture ? 1 : 0, &c));
  struct Free {
    datamunge_algorithms_PrimeSieveRun* r;
    ~Free() { datamunge_algorithms_PrimeSieveRun_free(r); }
  } guard{&c};
  PrimeSieveRun r;
  r.mask.resize(c.mask_size);
  for (std::size_t i = 0; i < c.mask_size; ++i)
    r.mask[i] = datamunge_algorithms_PrimeSieveRun_is_prime(&c, i);
  r.primes.assign(c.primes, c.primes + c.primes_size);
  r.strikes = c.strike_count;
  r.stages.reserve(c.stages_size);
  for (std::size_t i = 0; i < c.stages_size; ++i) {
    const auto&     s = c.stages[i];
    PrimeSieveStage e;
    e.prime = s.prime;
    e.strikes.assign(c.strikes + s.strikes_offset, c.strikes + s.strikes_offset + s.strikes_size);
    e.newly_composite = s.newly_composite;
    r.stages.push_back(std::move(e));
  }
  return r;
}
} // namespace
PrimeSieveRun prime_sieve_run(std::uint64_t n, const PrimeSieveOptions& o) {
  return run(n, o, false);
}
PrimeSieveRun prime_sieve_trace(std::uint64_t n, const PrimeSieveOptions& o) {
  return run(n, o, true);
}
std::vector<bool> prime_sieve(std::uint64_t n) {
  return prime_sieve_run(n).mask;
}
std::vector<std::uint64_t> primes_up_to(std::uint64_t n) {
  return prime_sieve_run(n).primes;
}
} // namespace datamunge::algorithms
