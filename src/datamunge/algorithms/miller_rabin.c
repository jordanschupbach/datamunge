/** @file miller_rabin.c
 *  @brief Shared strong-round producer with optional capture (miller_rabin.h). */
#include <datamunge/algorithms/miller_rabin.h>
#include <string.h>

typedef datamunge_algorithms_MillerRabinRoundTrace Trace;

static const uint64_t witnesses[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};

static unsigned ctz64(uint64_t x) {
  unsigned c = 0;
  if (!x) return 64;
  while (!(x & 1u)) {
    x >>= 1;
    ++c;
  }
  return c;
}

static size_t bit_width64(uint64_t x) {
  size_t w = 0;
  while (x) {
    ++w;
    x >>= 1;
  }
  return w;
}

static uint64_t mulm(uint64_t a, uint64_t b, uint64_t m) {
  uint64_t r = 0;
  (void)datamunge_algorithms_mul_mod(a, b, m, &r);
  return r;
}

static datamunge_status round_(uint64_t n, uint64_t a, Trace* trace, size_t cap, bool* passed) {
  unsigned s, r;
  uint64_t d, x = 0;
  *passed = false;
  if (n < 2) return DATAMUNGE_OK;
  if (n % 2 == 0) {
    *passed = n == 2;
    return DATAMUNGE_OK;
  }
  a %= n;
  if (trace) trace->reduced_base = a;
  if (a == 0) {
    *passed = true;
    return DATAMUNGE_OK;
  }
  s = ctz64(n - 1);
  d = (n - 1) >> s;
  if (trace) {
    const size_t bound = bit_width64(d) + s;
    if (cap && bound > cap)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "miller_rabin_round_trace: record bound exceeded");
    trace->d = d;
    trace->s = s;
    DATAMUNGE_TRY(datamunge_algorithms_mod_pow_trace(a, d, n, 64, &trace->powering));
    trace->powered = true;
    x = trace->powering.result;
  } else {
    (void)datamunge_algorithms_mod_pow(a, d, n, &x);
  }
  if (trace) trace->residues[trace->residue_count++] = x;
  if (x == 1 || x == n - 1) {
    *passed = true;
    return DATAMUNGE_OK;
  }
  for (r = 1; r < s; ++r) {
    x = mulm(x, x, n);
    if (trace) trace->residues[trace->residue_count++] = x;
    if (x == n - 1) {
      *passed = true;
      return DATAMUNGE_OK;
    }
  }
  return DATAMUNGE_OK;
}

bool datamunge_algorithms_is_strong_probable_prime_base(uint64_t n, uint64_t a) {
  bool p = false;
  (void)round_(n, a, NULL, 0, &p);
  return p;
}

datamunge_status datamunge_algorithms_miller_rabin_round_trace(uint64_t n, uint64_t a, size_t cap, Trace* out) {
  bool p = false;
  memset(out, 0, sizeof(*out));
  out->n = n;
  out->base = a;
  DATAMUNGE_TRY(round_(n, a, out, cap, &p));
  out->passed = p;
  return DATAMUNGE_OK;
}

bool datamunge_algorithms_is_probable_prime(uint64_t n) {
  size_t i;
  if (n < 2) return false;
  for (i = 0; i < sizeof witnesses / sizeof witnesses[0]; ++i) {
    if (n == witnesses[i]) return true;
    if (n % witnesses[i] == 0) return false;
  }
  for (i = 0; i < sizeof witnesses / sizeof witnesses[0]; ++i)
    if (!datamunge_algorithms_is_strong_probable_prime_base(n, witnesses[i])) return false;
  return true;
}
