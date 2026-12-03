/** @file number_theory_more.c
 *  @brief Jacobi symbol, Lucas sequences and Baillie-PSW (C port of number_theory_more.cpp).
 */
#include <datamunge/algorithms/number_theory_more.h>
#include <math.h>
#include <stddef.h>

#include "../base/platform/int128.h"

#define mulmod datamunge_mulmod64

static uint64_t powmod(uint64_t a, uint64_t e, uint64_t m) {
  uint64_t r = 1 % m;
  a %= m;
  while (e) {
    if (e & 1) r = mulmod(r, a, m);
    a = mulmod(a, a, m);
    e >>= 1;
  }
  return r;
}

static bool miller_rabin_base(uint64_t n, uint64_t a) {
  if (a % n == 0) return true;
  uint64_t d = n - 1;
  int s = 0;
  while ((d & 1) == 0) {
    d >>= 1;
    ++s;
  }
  uint64_t x = powmod(a, d, n);
  if (x == 1 || x == n - 1) return true;
  for (int r = 1; r < s; ++r) {
    x = mulmod(x, x, n);
    if (x == n - 1) return true;
  }
  return false;
}

static uint64_t addmod(uint64_t a, uint64_t b, uint64_t n) { return a >= n - b ? a - (n - b) : a + b; }

static uint64_t submod(uint64_t a, uint64_t b, uint64_t n) { return a >= b ? a - b : a + (n - b); }

static uint64_t reduce_signed(long long v, uint64_t n) {
  if (v >= 0) return (uint64_t)v % n;
  const uint64_t m = (uint64_t)(-(v + 1)) % n;
  return n - 1 - m;
}

static bool is_square(uint64_t n) {
  uint64_t r = (uint64_t)sqrt((double)n);
  if (0xFFFFFFFFULL < r) r = 0xFFFFFFFFULL;
  while (r > 0 && r * r > n) --r;
  while (r < 0xFFFFFFFFULL && (r + 1) * (r + 1) <= n) ++r;
  return r * r == n;
}

/* Jacobi symbol for odd n > 0 (validated by the caller). */
static int jacobi(long long a, uint64_t n) {
  uint64_t x = reduce_signed(a, n), m = n;
  int result = 1;
  while (x != 0) {
    while ((x & 1) == 0) {
      x >>= 1;
      if (m % 8 == 3 || m % 8 == 5) result = -result;
    }
    const uint64_t t = x;
    x = m;
    m = t;
    if (x % 4 == 3 && m % 4 == 3) result = -result;
    x %= m;
  }
  return m == 1 ? result : 0;
}

datamunge_status datamunge_algorithms_jacobi_symbol(long long a, uint64_t n, int* out) {
  if (n == 0 || n % 2 == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "jacobi_symbol: n must be odd and positive");
  *out = jacobi(a, n);
  return DATAMUNGE_OK;
}

/* Selfridge parameters for odd n >= 3 (validated by the caller). */
static datamunge_algorithms_SelfridgeParameters selfridge(uint64_t n) {
  datamunge_algorithms_SelfridgeParameters out = {0, 1, 0, false};
  if (is_square(n)) {
    out.perfect_square = true;
    return out;
  }
  long long D = 5;
  while (jacobi(D, n) != -1) D = D > 0 ? -(D + 2) : -(D - 2);
  out.D = D;
  out.Q = (1 - D) / 4;
  return out;
}

datamunge_status datamunge_algorithms_selfridge_parameters(uint64_t n, datamunge_algorithms_SelfridgeParameters* out) {
  if (n < 3 || n % 2 == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "selfridge_parameters: n must be odd and at least 3");
  *out = selfridge(n);
  return DATAMUNGE_OK;
}

/* Lucas terms for odd n (validated by the caller). */
static datamunge_algorithms_LucasTerms lucas(uint64_t k, long long P, long long Q, uint64_t n) {
  datamunge_algorithms_LucasTerms out = {0, 0, 0};
  if (n == 1) return out;
  const uint64_t Pm = reduce_signed(P, n), Qm = reduce_signed(Q, n);
  const uint64_t Dm = submod(mulmod(Pm, Pm, n), mulmod(4 % n, Qm, n), n);
  const uint64_t half = (n + 1) / 2;
  if (k == 0) {
    out.V = 2 % n;
    out.Qk = 1 % n;
    return out;
  }
  uint64_t U = 1 % n, V = Pm, Qk = Qm;
  int hb = 63;
  while (!((k >> hb) & 1)) --hb;
  for (int i = hb - 1; i >= 0; --i) {
    U = mulmod(U, V, n);
    V = submod(mulmod(V, V, n), addmod(Qk, Qk, n), n);
    Qk = mulmod(Qk, Qk, n);
    if ((k >> i) & 1) {
      const uint64_t nU = mulmod(addmod(mulmod(Pm, U, n), V, n), half, n);
      const uint64_t nV = mulmod(addmod(mulmod(Dm, U, n), mulmod(Pm, V, n), n), half, n);
      U = nU;
      V = nV;
      Qk = mulmod(Qk, Qm, n);
    }
  }
  out.U = U;
  out.V = V;
  out.Qk = Qk;
  return out;
}

datamunge_status datamunge_algorithms_lucas_sequence_mod(uint64_t k, long long P, long long Q, uint64_t n,
                                                         datamunge_algorithms_LucasTerms* out) {
  if (n % 2 == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lucas_sequence_mod: n must be odd");
  *out = lucas(k, P, Q, n);
  return DATAMUNGE_OK;
}

bool datamunge_algorithms_lucas_probable_prime(uint64_t n) {
  if (n == 2) return true;
  if (n < 2 || n % 2 == 0) return false;
  const datamunge_algorithms_SelfridgeParameters s = selfridge(n);
  if (s.perfect_square) return false;
  if (n == 3 || n == 5) return true;
  return lucas(n + 1, s.P, s.Q, n).U == 0;
}

bool datamunge_algorithms_strong_lucas_probable_prime(uint64_t n) {
  if (n == 2) return true;
  if (n < 2 || n % 2 == 0) return false;
  const datamunge_algorithms_SelfridgeParameters sp = selfridge(n);
  if (sp.perfect_square) return false;
  if (n == 3 || n == 5) return true;
  uint64_t d = n + 1;
  if (d == 0) return false; /* n = 2^64 - 1: the original looped forever */
  int s = 0;
  while ((d & 1) == 0) {
    d >>= 1;
    ++s;
  }
  datamunge_algorithms_LucasTerms t = lucas(d, sp.P, sp.Q, n);
  if (t.U == 0 || t.V == 0) return true;
  for (int r = 1; r < s; ++r) {
    t.V = submod(mulmod(t.V, t.V, n), addmod(t.Qk, t.Qk, n), n);
    t.Qk = mulmod(t.Qk, t.Qk, n);
    if (t.V == 0) return true;
  }
  return false;
}

bool datamunge_algorithms_baillie_psw(uint64_t n) {
  static const uint64_t small[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
  if (n < 2) return false;
  for (size_t i = 0; i < sizeof small / sizeof small[0]; ++i) {
    if (n == small[i]) return true;
    if (n % small[i] == 0) return false;
  }
  if (!miller_rabin_base(n, 2)) return false;
  return datamunge_algorithms_strong_lucas_probable_prime(n);
}
