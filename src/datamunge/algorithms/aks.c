/** @file aks.c
 *  @brief AKS primality: perfect powers, the modulus r, ring powers and the step trace (see aks.h).
 */
#include <datamunge/algorithms/aks.h>
#include <datamunge/base/alloc.h>

#include "../base/platform/int128.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

static uint64_t gcd64(uint64_t a, uint64_t b) {
  while (b != 0) {
    const uint64_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

/* Product of two polynomials modulo (x^r - 1, n) (cyclic convolution) into out. For n < 2^32
 * the products are summed in 128 bits (hi, lo) and reduced once per coefficient. */
static void cyclic_mul(const uint64_t* a, const uint64_t* b, size_t r, uint64_t n, uint64_t* hi, uint64_t* lo,
                       uint64_t* out) {
  const bool small = n < ((uint64_t)1 << 32);
  memset(hi, 0, r * sizeof *hi);
  memset(lo, 0, r * sizeof *lo);
  for (size_t i = 0; i < r; ++i) {
    if (a[i] == 0) continue;
    const uint64_t ai = a[i];
    size_t k = i;
    for (size_t j = 0; j < r; ++j, ++k) {
      if (k == r) k = 0;
      if (small) {
        uint64_t plo;
        const uint64_t phi = datamunge_mul64(ai, b[j], &plo);
        const uint64_t sum = lo[k] + plo;
        hi[k] += phi + (sum < plo);
        lo[k] = sum;
      } else {
        const uint64_t x = datamunge_mulmod64(ai, b[j], n);
        lo[k] = lo[k] >= n - x ? lo[k] - (n - x) : lo[k] + x;
      }
    }
  }
  for (size_t k = 0; k < r; ++k) out[k] = small ? datamunge_mod128(hi[k], lo[k], n) : lo[k] % n;
}

static uint64_t order_unchecked(uint64_t n, uint64_t r) {
  if (r == 1) return 1;
  if (gcd64(n % r, r) != 1) return 0;
  uint64_t k = 1, cur = n % r;
  while (cur != 1) {
    cur = datamunge_mulmod64(cur, n % r, r);
    ++k;
  }
  return k;
}

datamunge_status datamunge_algorithms_multiplicative_order(uint64_t n, uint64_t r, uint64_t* out) {
  if (r == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multiplicative_order: r must be positive");
  *out = order_unchecked(n, r);
  return DATAMUNGE_OK;
}

uint64_t datamunge_algorithms_euler_totient(uint64_t n) {
  uint64_t phi = n, m = n;
  for (uint64_t p = 2; p * p <= m; ++p)
    if (m % p == 0) {
      while (m % p == 0) m /= p;
      phi -= phi / p;
    }
  if (m > 1) phi -= phi / m;
  return phi;
}

/* Whether c^e == n exactly (products beyond n stop early). */
static bool is_power(uint64_t c, int e, uint64_t n) {
  uint64_t p = 1;
  for (int i = 0; i < e; ++i) {
    uint64_t low;
    const uint64_t high = datamunge_mul64(p, c, &low);
    if (high != 0 || low > n) return false;
    p = low;
  }
  return p == n;
}

void datamunge_algorithms_perfect_power(uint64_t n, uint64_t* base, int* exponent) {
  for (int e = 63; e >= 2; --e) {
    if (n < 4) break;
    const uint64_t b = (uint64_t)llround(pow((double)n, 1.0 / e));
    const uint64_t cand[3] = {b > 0 ? b - 1 : 0, b, b + 1};
    for (int i = 0; i < 3; ++i)
      if (cand[i] >= 2 && is_power(cand[i], e, n)) {
        *base = cand[i];
        *exponent = e;
        return;
      }
  }
  *base = n;
  *exponent = 1;
}

static uint64_t aks_r_unchecked(uint64_t n) {
  const double log2n = log2((double)n);
  const double bound = log2n * log2n;
  for (uint64_t r = 2;; ++r) {
    if (r >= n) return r;
    if (gcd64(n % r, r) != 1) continue;
    if ((double)order_unchecked(n, r) > bound) return r;
  }
}

datamunge_status datamunge_algorithms_aks_r(uint64_t n, uint64_t* out) {
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "aks_r: n must be at least 2");
  *out = aks_r_unchecked(n);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_aks_power(uint64_t a, uint64_t n, uint64_t r, uint64_t** out) {
  *out = NULL;
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "aks_power: n must be at least 2");
  if (r == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "aks_power: r must be positive");
  if (r > (uint64_t)(PTRDIFF_MAX / sizeof(uint64_t)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  const size_t m = (size_t)r;
  uint64_t* buf = datamunge_calloc(5 * m, sizeof *buf);
  if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "aks_power: out of memory");
  uint64_t* result = datamunge_calloc(m, sizeof *result);
  if (!result) {
    datamunge_free(buf);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "aks_power: out of memory");
  }
  uint64_t *base = buf, *tmp = buf + m, *hi = buf + 2 * m, *lo = buf + 3 * m, *tmp2 = buf + 4 * m;
  result[0] = 1;
  base[0] = a % n;
  base[1 % m] = (base[1 % m] + 1) % n;
  for (uint64_t e = n; e > 0; e >>= 1) {
    if (e & 1U) {
      cyclic_mul(result, base, m, n, hi, lo, tmp);
      memcpy(result, tmp, m * sizeof *tmp);
    }
    if (e > 1) {
      cyclic_mul(base, base, m, n, hi, lo, tmp2);
      memcpy(base, tmp2, m * sizeof *tmp2);
    }
  }
  datamunge_free(buf);
  *out = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_aks_congruence_holds(uint64_t n, uint64_t r, uint64_t a, bool* out) {
  uint64_t* lhs = NULL;
  DATAMUNGE_TRY(datamunge_algorithms_aks_power(a, n, r, &lhs));
  /* rhs = x^(n mod r) + (a mod n), with the two terms merged when n mod r is 0. */
  const uint64_t k = n % r;
  bool eq = true;
  for (uint64_t i = 0; i < r && eq; ++i) {
    uint64_t want = i == k ? 1 : 0;
    if (i == 0) want = (want + a) % n;
    eq = lhs[i] == want;
  }
  datamunge_free(lhs);
  *out = eq;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_aks_trace(uint64_t n, bool check_congruences,
                                                datamunge_algorithms_AksTrace* t) {
  memset(t, 0, sizeof *t);
  t->n = n;
  if (n < 2) {
    t->decided_by = "n < 2";
    return DATAMUNGE_OK;
  }
  uint64_t b;
  int e;
  datamunge_algorithms_perfect_power(n, &b, &e);
  if (e >= 2) {
    t->decided_by = "perfect power";
    t->power_base = b;
    t->power_exponent = e;
    return DATAMUNGE_OK;
  }
  t->r = aks_r_unchecked(n);
  t->order = gcd64(n % t->r, t->r) == 1 ? order_unchecked(n, t->r) : 0;
  for (uint64_t a = 2; a <= t->r && a < n; ++a) {
    const uint64_t g = gcd64(a, n);
    if (g > 1 && g < n) {
      t->decided_by = "small factor";
      t->factor = g;
      return DATAMUNGE_OK;
    }
  }
  if (n <= t->r) {
    t->decided_by = "n <= r";
    t->is_prime = true;
    return DATAMUNGE_OK;
  }
  const uint64_t phi = datamunge_algorithms_euler_totient(t->r);
  t->a_max = (uint64_t)(sqrt((double)phi) * log2((double)n));
  if (!check_congruences) {
    t->decided_by = "congruences not checked";
    return DATAMUNGE_OK;
  }
  for (uint64_t a = 1; a <= t->a_max; ++a) {
    ++t->congruences_checked;
    bool holds = false;
    DATAMUNGE_TRY(datamunge_algorithms_aks_congruence_holds(n, t->r, a, &holds));
    if (!holds) {
      t->decided_by = "congruence fails";
      t->witness_a = a;
      return DATAMUNGE_OK;
    }
  }
  t->decided_by = "all congruences hold";
  t->is_prime = true;
  return DATAMUNGE_OK;
}
