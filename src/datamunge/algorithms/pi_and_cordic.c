/** @file pi_and_cordic.c
 *  @brief BBP digit extraction and exact Machin hex digits (pi_and_cordic.h). */
#include <datamunge/algorithms/pi_and_cordic.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static const char HEX[] = "0123456789ABCDEF";

/* 16^e mod m by fast modular exponentiation */
static long long modpow16(long long e, long long m) {
  long long r = 1 % m;
  long long b = 16 % m;
  while (e > 0) {
    if (e & 1) r = (r * b) % m;
    b = (b * b) % m;
    e >>= 1;
  }
  return r;
}

/* frac(16^n sum_k 1 / ((8k + j) 16^k)): modular head, short convergent tail */
static double bbp_series(int j, int n) {
  double s = 0.0;
  int k;
  for (k = 0; k <= n; ++k) {
    const long long denom = 8LL * k + j;
    s += (double)modpow16(n - k, denom) / (double)denom;
    s -= floor(s);
  }
  for (k = n + 1; k <= n + 24; ++k) {
    const double term = pow(16.0, (double)(n - k)) / (double)(8 * k + j);
    s += term;
    if (term < 1e-18) break;
  }
  return s - floor(s);
}

static double bbp(int n) {
  return 4.0 * bbp_series(1, n) - 2.0 * bbp_series(4, n) - bbp_series(5, n) - bbp_series(6, n);
}

int datamunge_algorithms_bbp_pi_hex_digit(int n) {
  double x = bbp(n);
  x -= floor(x);
  return (int)(x * 16.0);
}

datamunge_status datamunge_algorithms_bbp_pi_fraction(int n, double* out) {
  double x;
  if (n < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bbp_pi_fraction: n must be non-negative");
  x = bbp(n);
  *out = x - floor(x);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_bbp_pi_hex_digits(int n, int count, char* out) {
  double x;
  int i;
  if (n < 0 || count < 1 || count > 12)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bbp_pi_hex_digits: need n >= 0 and 1 <= count <= 12");
  DATAMUNGE_TRY(datamunge_algorithms_bbp_pi_fraction(n, &x));
  for (i = 0; i < count; ++i) {
    int d;
    x *= 16.0;
    d = (int)x;
    out[i] = HEX[d];
    x -= d;
  }
  out[count] = '\0';
  return DATAMUNGE_OK;
}

/* ---- fixed point: limb 0 is the integer part, limbs 1.. the fraction in base 2^32 ---- */

/* x /= d from limb `from` on (earlier limbs are zero); truncates */
static void divide_small(uint32_t* x, size_t size, uint32_t d, size_t from) {
  uint64_t rem = 0;
  size_t i;
  for (i = from; i < size; ++i) {
    const uint64_t cur = (rem << 32) | x[i];
    x[i] = (uint32_t)(cur / d);
    rem = cur % d;
  }
}

/* acc += t or acc -= t */
static void add_signed(uint32_t* acc, const uint32_t* t, size_t size, int subtract) {
  int64_t carry = 0;
  size_t i;
  for (i = size; i-- > 0;) {
    int64_t v = (int64_t)acc[i] + (subtract ? -(int64_t)t[i] : (int64_t)t[i]) + carry;
    carry = 0;
    if (v < 0) {
      v += (int64_t)1 << 32;
      carry = -1;
    } else if (v >= ((int64_t)1 << 32)) {
      v -= (int64_t)1 << 32;
      carry = 1;
    }
    acc[i] = (uint32_t)v;
  }
}

/* sum = m arctan(1/x); power and term are scratch; all have size limbs + 1 */
static void scaled_arctan_inverse(uint32_t x, uint32_t m, size_t size, uint32_t* sum, uint32_t* power,
                                  uint32_t* term) {
  const uint32_t x2 = x * x;
  size_t lead = 0;
  uint32_t k;
  memset(sum, 0, size * sizeof(uint32_t));
  memset(power, 0, size * sizeof(uint32_t));
  memset(term, 0, size * sizeof(uint32_t));
  power[0] = m;
  divide_small(power, size, x, 0);
  for (k = 0;; ++k) {
    while (lead < size && power[lead] == 0) ++lead;
    if (lead == size) break;
    memset(term, 0, lead * sizeof(uint32_t));
    memcpy(term + lead, power + lead, (size - lead) * sizeof(uint32_t));
    divide_small(term, size, 2 * k + 1, lead);
    add_signed(sum, term, size, (k & 1U) != 0);
    divide_small(power, size, x2, lead);
  }
}

datamunge_status datamunge_algorithms_pi_hex_digits(int count, char** out) {
  size_t size, i, len = 0;
  uint32_t *pi, *other, *power, *term;
  char* s;
  *out = NULL;
  if (count < 1 || count > 1000000)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pi_hex_digits: count must be in [1, 1000000]");
  size = (size_t)count / 8 + 4 + 1; /* 3+ guard limbs, plus the integer limb */
  pi = (uint32_t*)datamunge_alloc(4 * size * sizeof(uint32_t));
  s = (char*)datamunge_alloc((size_t)count + 1);
  if (!pi || !s) {
    datamunge_free(pi);
    datamunge_free(s);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "pi_hex_digits: out of memory");
  }
  other = pi + size;
  power = other + size;
  term = power + size;
  scaled_arctan_inverse(5, 16, size, pi, power, term);
  scaled_arctan_inverse(239, 4, size, other, power, term);
  add_signed(pi, other, size, 1);
  for (i = 1; i < size && len < (size_t)count; ++i) {
    int shift;
    for (shift = 28; shift >= 0 && len < (size_t)count; shift -= 4) s[len++] = HEX[(pi[i] >> shift) & 0xFU];
  }
  s[len] = '\0';
  datamunge_free(pi);
  *out = s;
  return DATAMUNGE_OK;
}
