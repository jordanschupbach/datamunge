/** @file primality.c
 *  @brief Seeded Fermat probable-prime test (see primality.h). */
#include <datamunge/algorithms/modular_exponentiation.h>
#include <datamunge/algorithms/primality.h>
#include <datamunge/base/alloc.h>

#include <string.h>

/** @brief SplitMix64 step. */
static uint64_t splitmix(uint64_t* state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

/** @brief Euclid's gcd (std::gcd for unsigned values). */
static uint64_t gcd_u64(uint64_t a, uint64_t b) {
  while (b) {
    const uint64_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

datamunge_status datamunge_algorithms_fermat_base_test(uint64_t n, uint64_t base,
                                                       datamunge_algorithms_FermatBaseResult* out) {
  if (n < 2 || !base || base >= n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Fermat base requires n>=2 and 1<=base<n");
  datamunge_algorithms_FermatBaseResult r;
  memset(&r, 0, sizeof r);
  r.n = n;
  r.base = base;
  r.common_divisor = gcd_u64(base, n);
  DATAMUNGE_TRY(datamunge_algorithms_mod_pow(base, n - 1, n, &r.residue));
  r.passes = r.residue == 1;
  *out = r;
  return DATAMUNGE_OK;
}

/** @brief Shared seeded kernel; @p trace (may be NULL) receives the rows. */
static datamunge_status kernel(uint64_t n, int rounds, uint64_t seed, datamunge_algorithms_FermatPrimalityTrace* trace,
                               size_t max_entries, datamunge_algorithms_FermatPrimalityOutcome* result) {
  if (rounds <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Fermat primality rounds must be positive");
  datamunge_algorithms_FermatPrimalityOutcome out;
  memset(&out, 0, sizeof out);
  out.stop = DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_BELOW_TWO;
  out.n = n;
  out.seed = seed;
  out.requested_rounds = rounds;
  if (n < 2) {
    *result = out;
    return DATAMUNGE_OK;
  }
  if (n == 2 || n == 3) {
    out.probable_prime = true;
    out.stop = DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_SMALL_PRIME;
    *result = out;
    return DATAMUNGE_OK;
  }
  if (n % 2 == 0) {
    out.stop = DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_EVEN;
    *result = out;
    return DATAMUNGE_OK;
  }
  uint64_t state = seed;
  size_t capacity = 0;
  for (int r = 0; r < rounds; ++r) {
    if (trace) {
      if (max_entries && trace->row_count >= max_entries)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fermat primality capture record limit exceeded");
      if (trace->row_count == capacity) {
        const size_t grown = capacity ? capacity * 2 : 16;
        void* p = datamunge_realloc(trace->rows, grown * sizeof(datamunge_algorithms_FermatBaseResult));
        if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
        trace->rows = (datamunge_algorithms_FermatBaseResult*)p;
        capacity = grown;
      }
    }
    const uint64_t base = 2 + splitmix(&state) % (n - 3);
    datamunge_algorithms_FermatBaseResult row;
    DATAMUNGE_TRY(datamunge_algorithms_fermat_base_test(n, base, &row));
    if (trace) {
      trace->rows[trace->row_count++] = row;
      ++trace->captured_entries;
    }
    ++out.completed_rounds;
    out.last_base = row.base;
    out.last_gcd = row.common_divisor;
    out.last_residue = row.residue;
    if (!row.passes) {
      out.stop = DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_WITNESS;
      *result = out;
      return DATAMUNGE_OK;
    }
  }
  out.probable_prime = true;
  out.stop = DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_ROUND_LIMIT;
  *result = out;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_FermatPrimalityTrace_free(datamunge_algorithms_FermatPrimalityTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->rows);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_fermat_probable_prime_work(uint64_t n, int rounds, uint64_t seed,
                                                                 datamunge_algorithms_FermatPrimalityOutcome* out) {
  return kernel(n, rounds, seed, NULL, 0, out);
}

datamunge_status datamunge_algorithms_fermat_probable_prime_trace(uint64_t n, int rounds, uint64_t seed,
                                                                  size_t max_entries,
                                                                  datamunge_algorithms_FermatPrimalityTrace* out) {
  datamunge_algorithms_FermatPrimalityTrace t;
  memset(&t, 0, sizeof t);
  const datamunge_status st = kernel(n, rounds, seed, &t, max_entries, &t.outcome);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_FermatPrimalityTrace_free(&t);
    memset(out, 0, sizeof *out);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fermat_base_census(uint64_t n, uint64_t first, uint64_t last, uint64_t max_bases,
                                                         datamunge_algorithms_FermatBaseCensus* out) {
  if (n < 2 || !first || first > last || last > n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Fermat census requires n>=2 and 1<=first<=last<=n");
  const uint64_t count = last - first;
  if (max_bases && count > max_bases) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fermat census work limit exceeded");
  datamunge_algorithms_FermatBaseCensus c;
  memset(&c, 0, sizeof c);
  c.n = n;
  c.first = first;
  c.last = last;
  for (uint64_t base = first; base < last; ++base) {
    datamunge_algorithms_FermatBaseResult r;
    DATAMUNGE_TRY(datamunge_algorithms_fermat_base_test(n, base, &r));
    ++c.total;
    if (r.common_divisor == 1) ++c.coprime;
    if (r.passes) ++c.passes;
  }
  *out = c;
  return DATAMUNGE_OK;
}

const char* datamunge_algorithms_fermat_primality_stop_name(datamunge_algorithms_FermatPrimalityStop stop) {
  switch (stop) {
    case DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_BELOW_TWO: return "below two";
    case DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_SMALL_PRIME: return "small prime";
    case DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_EVEN: return "even";
    case DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_WITNESS: return "witness";
    case DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_ROUND_LIMIT: return "rounds passed";
  }
  return "unknown";
}
