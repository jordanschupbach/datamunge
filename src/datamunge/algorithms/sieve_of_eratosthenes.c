/** @file sieve_of_eratosthenes.c
 *  @brief Overflow-safe marking producer. */
#include <datamunge/algorithms/sieve_of_eratosthenes.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

/* Largest bit count the original std::vector<bool> could hold. */
#define SIEVE_MAX_BITS ((size_t)PTRDIFF_MAX - 63)

static datamunge_status grow(void** data, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t c = *cap ? *cap * 2 : 16;
  while (c < need) c *= 2;
  void* p = datamunge_realloc(*data, c * elem);
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  *data = p;
  *cap = c;
  return DATAMUNGE_OK;
}

#define BIT(m, i) (((m)[(i) / 64] >> ((i) % 64)) & 1u)
#define CLEAR(m, i) ((m)[(i) / 64] &= ~((uint64_t)1 << ((i) % 64)))

datamunge_status datamunge_algorithms_prime_sieve_run(uint64_t n, datamunge_algorithms_PrimeSieveOptions o, int capture,
                                                      datamunge_algorithms_PrimeSieveRun* r) {
  if (o.max_n && n > o.max_n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "sieve: bound");
  memset(r, 0, sizeof *r);
  if (n < 2) return DATAMUNGE_OK;
  if (n >= SIZE_MAX || n + 1 > SIEVE_MAX_BITS) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "sieve: mask capacity");
  datamunge_status st = DATAMUNGE_OK;
  const size_t bits = (size_t)(n + 1), words = (bits + 63) / 64;
  r->mask = (uint64_t*)datamunge_alloc(words * sizeof(uint64_t));
  if (!r->mask) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  memset(r->mask, 0xff, words * sizeof(uint64_t));
  if (bits % 64) r->mask[words - 1] = ((uint64_t)1 << (bits % 64)) - 1;
  r->mask_size = bits;
  CLEAR(r->mask, 0);
  CLEAR(r->mask, 1);
  size_t records = 0, stages_cap = 0, strikes_cap = 0, primes_cap = 0;
  for (uint64_t p = 2; p <= n / p; ++p) {
    if (!BIT(r->mask, p)) continue;
    datamunge_algorithms_PrimeSieveStage stage;
    stage.prime = p;
    stage.strikes_offset = r->strikes_size;
    stage.strikes_size = 0;
    stage.newly_composite = 0;
    if (capture) {
      if (records == SIZE_MAX || (o.max_records && records >= o.max_records)) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "sieve: records");
        goto fail;
      }
      ++records;
    }
    for (uint64_t m = p * p;;) {
      if (r->strike_count == SIZE_MAX || (o.max_strikes && r->strike_count >= o.max_strikes)) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "sieve: strikes");
        goto fail;
      }
      ++r->strike_count;
      if (BIT(r->mask, m)) ++stage.newly_composite;
      CLEAR(r->mask, m);
      if (capture) {
        if (records == SIZE_MAX || (o.max_records && records >= o.max_records)) {
          st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "sieve: records");
          goto fail;
        }
        ++records;
        if ((st = grow((void**)&r->strikes, &strikes_cap, r->strikes_size + 1, sizeof(uint64_t))) != DATAMUNGE_OK) goto fail;
        r->strikes[r->strikes_size++] = m;
        ++stage.strikes_size;
      }
      if (n - m < p) break;
      m += p;
    }
    if (capture) {
      if ((st = grow((void**)&r->stages, &stages_cap, r->stages_size + 1, sizeof *r->stages)) != DATAMUNGE_OK) goto fail;
      r->stages[r->stages_size++] = stage;
    }
  }
  for (uint64_t i = 2; i <= n; ++i)
    if (BIT(r->mask, i)) {
      if ((st = grow((void**)&r->primes, &primes_cap, r->primes_size + 1, sizeof(uint64_t))) != DATAMUNGE_OK) goto fail;
      r->primes[r->primes_size++] = i;
    }
  return DATAMUNGE_OK;
fail:
  datamunge_algorithms_PrimeSieveRun_free(r);
  return st;
}

void datamunge_algorithms_PrimeSieveRun_free(datamunge_algorithms_PrimeSieveRun* run) {
  if (!run) return;
  datamunge_free(run->mask);
  datamunge_free(run->primes);
  datamunge_free(run->stages);
  datamunge_free(run->strikes);
  memset(run, 0, sizeof *run);
}
