/** @file sieve_of_atkin.c
 *  @brief Sieve of Atkin with operation counts, Eratosthenes counts, li(x) and Riemann's R(x).
 */
#include <datamunge/algorithms/sieve_of_atkin.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

/* Largest y >= 0 with y * y <= v. */
static uint64_t isqrt_u64(uint64_t v) {
  uint64_t r = (uint64_t)sqrtl((long double)v);
  while (r * r > v) --r;
  while ((r + 1) * (r + 1) <= v) ++r;
  return r;
}

/* Packed flags over [0, limit]. */
typedef struct bitset {
  uint8_t* bits;
} bitset;

static datamunge_status bitset_init(bitset* b, uint64_t limit) {
  const uint64_t bytes = limit / 8 + 1;
  if (bytes > (uint64_t)SIZE_MAX) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  b->bits = (uint8_t*)datamunge_alloc((size_t)bytes);
  if (!b->bits) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  memset(b->bits, 0, (size_t)bytes);
  return DATAMUNGE_OK;
}

static int bit_get(const bitset* b, uint64_t i) { return (b->bits[i >> 3] >> (i & 7)) & 1; }
static void bit_flip(bitset* b, uint64_t i) { b->bits[i >> 3] ^= (uint8_t)(1u << (i & 7)); }
static void bit_clear(bitset* b, uint64_t i) { b->bits[i >> 3] &= (uint8_t)~(1u << (i & 7)); }
static void bit_set(bitset* b, uint64_t i) { b->bits[i >> 3] |= (uint8_t)(1u << (i & 7)); }

/* Sieve of Atkin over [0, limit] with each form restricted to its region. */
static datamunge_status atkin_kernel(uint64_t limit, bitset* sieve, datamunge_algorithms_SieveWork* work) {
  uint64_t points = 0, toggles = 0, removals = 0;
  uint64_t x, y, r;
  DATAMUNGE_TRY(bitset_init(sieve, limit));
  /* 4x^2 + y^2 <= limit */
  for (x = 1; 4 * x * x < limit; ++x) {
    const uint64_t ymax = isqrt_u64(limit - 4 * x * x);
    for (y = 1; y <= ymax; ++y) {
      const uint64_t n = 4 * x * x + y * y, m = n % 12;
      ++points;
      if (m == 1 || m == 5) {
        bit_flip(sieve, n);
        ++toggles;
      }
    }
  }
  /* 3x^2 + y^2 <= limit */
  for (x = 1; 3 * x * x < limit; ++x) {
    const uint64_t ymax = isqrt_u64(limit - 3 * x * x);
    for (y = 1; y <= ymax; ++y) {
      const uint64_t n = 3 * x * x + y * y;
      ++points;
      if (n % 12 == 7) {
        bit_flip(sieve, n);
        ++toggles;
      }
    }
  }
  /* 3x^2 - y^2 <= limit with x > y >= 1: y >= sqrt(3x^2 - limit) when 3x^2 > limit. */
  for (x = 2; 2 * x * x + 2 * x - 1 <= limit; ++x) {
    const uint64_t three = 3 * x * x;
    uint64_t ymin = 1;
    if (three > limit) {
      ymin = isqrt_u64(three - limit);
      if (ymin * ymin < three - limit) ++ymin;
      if (ymin == 0) ymin = 1;
    }
    for (y = ymin; y < x; ++y) {
      const uint64_t n = three - y * y;
      ++points;
      if (n % 12 == 11) {
        bit_flip(sieve, n);
        ++toggles;
      }
    }
  }
  /* Clear multiples of squares of primes: a number with a square factor can pass the parity test. */
  for (r = 5; r * r <= limit; ++r)
    if (bit_get(sieve, r)) {
      uint64_t m;
      for (m = r * r; m <= limit; m += r * r) {
        bit_clear(sieve, m);
        ++removals;
      }
    }
  if (work) {
    work->lattice_points = points;
    work->toggles = toggles;
    work->square_removals = removals;
  }
  return DATAMUNGE_OK;
}

/* Riemann zeta at s >= 2 by Euler-Maclaurin summation (error well below 1e-15). */
static double zeta(double s) {
  enum { N = 20 };
  double sum = 0.0;
  double n;
  int k;
  for (k = 1; k < N; ++k) sum += pow((double)k, -s);
  n = N;
  sum += pow(n, 1.0 - s) / (s - 1.0) + 0.5 * pow(n, -s) + s * pow(n, -s - 1.0) / 12.0 -
         s * (s + 1.0) * (s + 2.0) * pow(n, -s - 3.0) / 720.0;
  return sum;
}

datamunge_status datamunge_algorithms_atkin_primes(uint64_t limit, uint64_t** out, size_t* count) {
  bitset sieve;
  uint64_t n, total;
  uint64_t* primes;
  size_t k = 0;
  *out = NULL;
  *count = 0;
  if (limit < 2) return DATAMUNGE_OK;
  DATAMUNGE_TRY(atkin_kernel(limit, &sieve, NULL));
  total = 1 + (limit >= 3);
  for (n = 5; n <= limit; ++n) total += (uint64_t)bit_get(&sieve, n);
  if (total > SIZE_MAX / sizeof(uint64_t)) {
    datamunge_free(sieve.bits);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  primes = (uint64_t*)datamunge_alloc((size_t)total * sizeof(uint64_t));
  if (!primes) {
    datamunge_free(sieve.bits);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  primes[k++] = 2;
  if (limit >= 3) primes[k++] = 3;
  for (n = 5; n <= limit; ++n)
    if (bit_get(&sieve, n)) primes[k++] = n;
  datamunge_free(sieve.bits);
  *out = primes;
  *count = k;
  return DATAMUNGE_OK;
}

uint64_t datamunge_algorithms_atkin_form_representations(uint64_t n, datamunge_algorithms_AtkinForm form) {
  uint64_t count = 0, x;
  switch (form) {
    case DATAMUNGE_ALGORITHMS_ATKIN_FOUR_X_SQUARED_PLUS_Y_SQUARED:
      for (x = 1; 4 * x * x < n; ++x) {
        const uint64_t rest = n - 4 * x * x, y = isqrt_u64(rest);
        count += (y > 0 && y * y == rest);
      }
      break;
    case DATAMUNGE_ALGORITHMS_ATKIN_THREE_X_SQUARED_PLUS_Y_SQUARED:
      for (x = 1; 3 * x * x < n; ++x) {
        const uint64_t rest = n - 3 * x * x, y = isqrt_u64(rest);
        count += (y > 0 && y * y == rest);
      }
      break;
    case DATAMUNGE_ALGORITHMS_ATKIN_THREE_X_SQUARED_MINUS_Y_SQUARED:
      /* 3x^2 - y^2 = n with x > y >= 1 forces 2x^2 < n + 1, i.e. x <= sqrt(n / 2). */
      for (x = 1; 2 * x * x <= n + 1; ++x) {
        uint64_t rest, y;
        if (3 * x * x <= n) continue;
        rest = 3 * x * x - n;
        y = isqrt_u64(rest);
        count += (y > 0 && y < x && y * y == rest);
      }
      break;
  }
  return count;
}

int datamunge_algorithms_atkin_form_for(uint64_t n, datamunge_algorithms_AtkinForm* form) {
  switch (n % 12) {
    case 1:
    case 5: *form = DATAMUNGE_ALGORITHMS_ATKIN_FOUR_X_SQUARED_PLUS_Y_SQUARED; return 1;
    case 7: *form = DATAMUNGE_ALGORITHMS_ATKIN_THREE_X_SQUARED_PLUS_Y_SQUARED; return 1;
    case 11: *form = DATAMUNGE_ALGORITHMS_ATKIN_THREE_X_SQUARED_MINUS_Y_SQUARED; return 1;
    default: return 0;
  }
}

static void sieve_work_zero(datamunge_algorithms_SieveWork* w, uint64_t limit) {
  memset(w, 0, sizeof *w);
  w->limit = limit;
}

datamunge_status datamunge_algorithms_atkin_sieve_work(uint64_t limit, datamunge_algorithms_SieveWork* out) {
  datamunge_algorithms_SieveWork work;
  bitset sieve;
  uint64_t n;
  sieve_work_zero(&work, limit);
  if (limit >= 2) {
    DATAMUNGE_TRY(atkin_kernel(limit, &sieve, &work));
    work.primes = 1 + (limit >= 3);
    for (n = 5; n <= limit; ++n) work.primes += (uint64_t)bit_get(&sieve, n);
    datamunge_free(sieve.bits);
  }
  *out = work;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_eratosthenes_sieve_work(uint64_t limit, datamunge_algorithms_SieveWork* out) {
  datamunge_algorithms_SieveWork work;
  bitset composite;
  uint64_t p, n;
  sieve_work_zero(&work, limit);
  if (limit >= 2) {
    DATAMUNGE_TRY(bitset_init(&composite, limit));
    for (p = 2; p * p <= limit; ++p) {
      uint64_t m;
      if (bit_get(&composite, p)) continue;
      for (m = p * p; m <= limit; m += p) {
        bit_set(&composite, m);
        ++work.crossings;
      }
    }
    for (n = 2; n <= limit; ++n) work.primes += (uint64_t)!bit_get(&composite, n);
    datamunge_free(composite.bits);
  }
  *out = work;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_logarithmic_integral(double x, double* out) {
  /* Ramanujan's series: li(x) = gamma + ln ln x + sqrt(x) sum_n (-1)^(n-1) (ln x)^n / (n! 2^(n-1))
   *                             * sum_{k=0}^{floor((n-1)/2)} 1 / (2k + 1). */
  const double gamma = 0.57721566490153286061;
  double L, sum = 0.0, term = 1.0, inner = 0.0;
  int n;
  if (!(x > 1.0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "logarithmic_integral: x must exceed 1");
  L = log(x);
  for (n = 1; n < 400; ++n) {
    double t;
    term *= L / n;                          /* (ln x)^n / n! */
    if ((n - 1) % 2 == 0) inner += 1.0 / (n); /* adds 1/(2k+1) with 2k+1 = n */
    t = (n % 2 == 1 ? 1.0 : -1.0) * term / ldexp(1.0, n - 1) * inner;
    sum += t;
    if (fabs(t) < 1e-17 * fabs(sum) && n > 2 * L) break;
  }
  *out = gamma + log(L) + sqrt(x) * sum;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_riemann_prime_count(double x, double* out) {
  double L, sum = 1.0, power = 1.0; /* power = (ln x)^k / k! */
  int k;
  if (!(x >= 1.0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "riemann_prime_count: x must be at least 1");
  L = log(x);
  for (k = 1; k < 1000; ++k) {
    double t;
    power *= L / k;
    t = power / (k * zeta(k + 1.0));
    sum += t;
    if (t < 1e-17 * sum && k > L) break;
  }
  *out = sum;
  return DATAMUNGE_OK;
}
