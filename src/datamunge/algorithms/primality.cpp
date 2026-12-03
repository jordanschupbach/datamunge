/// @file primality.cpp
/// @brief C++ wrappers over the C seeded Fermat test (primality.h).

#include <datamunge/algorithms/primality.h>
#include <datamunge/algorithms/primality.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {

namespace {
/// @brief Converts a C base result.
FermatBaseResult convert(const datamunge_algorithms_FermatBaseResult& c) {
  FermatBaseResult r;
  r.n              = c.n;
  r.base           = c.base;
  r.common_divisor = c.common_divisor;
  r.residue        = c.residue;
  r.passes         = c.passes;
  return r;
}
/// @brief Converts a C outcome.
FermatPrimalityOutcome convert(const datamunge_algorithms_FermatPrimalityOutcome& c) {
  FermatPrimalityOutcome o;
  o.n                = c.n;
  o.seed             = c.seed;
  o.requested_rounds = c.requested_rounds;
  o.completed_rounds = c.completed_rounds;
  o.probable_prime   = c.probable_prime;
  o.stop             = static_cast<FermatPrimalityStop>(c.stop);
  o.last_base        = c.last_base;
  o.last_gcd         = c.last_gcd;
  o.last_residue     = c.last_residue;
  return o;
}
} // namespace

bool fermat_probable_prime(std::uint64_t n, int rounds, std::uint64_t seed) {
  return fermat_probable_prime_work(n, rounds, seed).probable_prime;
}
FermatBaseResult fermat_base_test(std::uint64_t n, std::uint64_t base) {
  datamunge_algorithms_FermatBaseResult c{};
  base::check(datamunge_algorithms_fermat_base_test(n, base, &c));
  return convert(c);
}
FermatPrimalityOutcome fermat_probable_prime_work(std::uint64_t n, int rounds, std::uint64_t seed) {
  datamunge_algorithms_FermatPrimalityOutcome c{};
  base::check(datamunge_algorithms_fermat_probable_prime_work(n, rounds, seed, &c));
  return convert(c);
}
FermatPrimalityTrace fermat_probable_prime_trace(
    std::uint64_t n,
    int           rounds,
    std::uint64_t seed,
    std::size_t   max_entries) {
  datamunge_algorithms_FermatPrimalityTrace c{};
  base::check(datamunge_algorithms_fermat_probable_prime_trace(n, rounds, seed, max_entries, &c));
  base::Handle<datamunge_algorithms_FermatPrimalityTrace, datamunge_algorithms_FermatPrimalityTrace_free> owned(&c);
  FermatPrimalityTrace t;
  t.outcome = convert(c.outcome);
  t.rows.reserve(c.row_count);
  for (std::size_t i = 0; i < c.row_count; ++i)
    t.rows.push_back(convert(c.rows[i]));
  t.captured_entries = c.captured_entries;
  return t;
}
FermatBaseCensus fermat_base_census(
    std::uint64_t n,
    std::uint64_t first,
    std::uint64_t last,
    std::uint64_t max_bases) {
  datamunge_algorithms_FermatBaseCensus c{};
  base::check(datamunge_algorithms_fermat_base_census(n, first, last, max_bases, &c));
  FermatBaseCensus out;
  out.n       = c.n;
  out.first   = c.first;
  out.last    = c.last;
  out.total   = c.total;
  out.coprime = c.coprime;
  out.passes  = c.passes;
  return out;
}
std::string_view fermat_primality_stop_name(FermatPrimalityStop stop) noexcept {
  return datamunge_algorithms_fermat_primality_stop_name(static_cast<datamunge_algorithms_FermatPrimalityStop>(stop));
}

} // namespace datamunge::algorithms
