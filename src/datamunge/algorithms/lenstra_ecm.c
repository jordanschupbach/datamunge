/** @file lenstra_ecm.c
 *  @brief Bounded affine stage-1 ECM with exact 128-bit modular products (see lenstra_ecm.h). */
#include <datamunge/algorithms/lenstra_ecm.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

#include "../base/platform/int128.h"

typedef uint64_t ecm_u;
typedef datamunge_algorithms_ECMPoint ecm_point;

/** @brief a * b mod n. */
static ecm_u ecm_mul(ecm_u a, ecm_u b, ecm_u n) {
  return datamunge_mulmod64(a, b, n);
}

/** @brief (a + b) mod n without 64-bit wrap. */
static ecm_u ecm_addm(ecm_u a, ecm_u b, ecm_u n) {
  const ecm_u low = a + b;
  return datamunge_mod128(low < a ? 1u : 0u, low, n);
}

/** @brief a - b mod n for normalized residues. */
static ecm_u ecm_sub(ecm_u a, ecm_u b, ecm_u n) {
  return a >= b ? a - b : n - (b - a);
}

/** @brief Greatest common divisor (std::gcd semantics, gcd(0, 0) = 0). */
static ecm_u ecm_gcd(ecm_u a, ecm_u b) {
  while (b) {
    const ecm_u t = a % b;
    a = b;
    b = t;
  }
  return a;
}

/** @brief Inverse of a residue coprime to n (extended Euclid with coefficients kept mod n). */
static ecm_u ecm_inverse(ecm_u a, ecm_u n) {
  ecm_u r = n, next = a, t = 0, nt = 1;
  while (next) {
    const ecm_u q = r / next, rr = r - q * next;
    const ecm_u tt = ecm_sub(t, ecm_mul(q % n, nt, n), n);
    r = next;
    next = rr;
    t = nt;
    nt = tt;
  }
  return t % n;
}

/** @brief Checked counter increment. */
static datamunge_status ecm_count(size_t* value) {
  if (*value == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ECM count overflow");
  ++*value;
  return DATAMUNGE_OK;
}

/** @brief Run state: work plus optional capture. */
typedef struct ecm_state {
  datamunge_algorithms_ECMWork work;   /**< Counters. */
  datamunge_algorithms_ECMTrace* trace; /**< Capture target or NULL. */
  size_t cap;                          /**< Record ceiling, zero off. */
  size_t power_cap, curve_cap, den_cap; /**< Capacities. */
} ecm_state;

/** @brief Grows @p *p for @p need elements of @p elem bytes. */
static datamunge_status ecm_reserve(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t c = *cap ? *cap : 16;
  while (c < need) c = c > SIZE_MAX / 2 ? need : 2 * c;
  if (c > (size_t)PTRDIFF_MAX / elem) return DATAMUNGE_NO_MEMORY;
  void* q = datamunge_realloc(*p, c * elem);
  if (!q) return DATAMUNGE_NO_MEMORY;
  *p = q;
  *cap = c;
  return DATAMUNGE_OK;
}

/** @brief Admits one record in trace mode. */
static datamunge_status ecm_record(ecm_state* s) {
  if (!s->trace) return DATAMUNGE_OK;
  if (s->cap && s->trace->captured_entries >= s->cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ECM actual capture quota");
  return ecm_count(&s->trace->captured_entries);
}

/** @brief The identity point. */
static ecm_point ecm_identity(void) {
  const ecm_point p = {0, 0, true};
  return p;
}

/** @brief One affine addition with optional evaluated-denominator record. */
static datamunge_status ecm_point_add(ecm_u n, ecm_u a, ecm_point p, ecm_point q, ecm_state* s, size_t curve,
                                      datamunge_algorithms_ECMAddition* out) {
  DATAMUNGE_TRY(ecm_count(&s->work.additions));
  datamunge_algorithms_ECMAddition e;
  memset(&e, 0, sizeof e);
  e.curve = curve;
  e.left = p;
  e.right = q;
  e.result = ecm_identity();
  if (p.infinity) {
    e.result = q;
    *out = e;
    return DATAMUNGE_OK;
  }
  if (q.infinity) {
    e.result = p;
    *out = e;
    return DATAMUNGE_OK;
  }
  if (p.x == q.x && ecm_addm(p.y, q.y, n) == 0) {
    *out = e;
    return DATAMUNGE_OK;
  }
  e.evaluated = true;
  if (p.x == q.x && p.y == q.y) {
    e.numerator = ecm_addm(ecm_mul(3 % n, ecm_mul(p.x, p.x, n), n), a, n);
    e.denominator = ecm_addm(p.y, p.y, n);
  } else {
    e.numerator = ecm_sub(q.y, p.y, n);
    e.denominator = ecm_sub(q.x, p.x, n);
  }
  e.gcd = ecm_gcd(e.denominator, n);
  DATAMUNGE_TRY(ecm_count(&s->work.denominator_gcds));
  if (e.gcd > 1 && e.gcd < n) {
    e.factor = e.gcd;
  } else if (e.gcd == 1) {
    e.inverted = true;
    DATAMUNGE_TRY(ecm_count(&s->work.inversions));
    e.slope = ecm_mul(e.numerator, ecm_inverse(e.denominator, n), n);
    const ecm_u x = ecm_sub(ecm_sub(ecm_mul(e.slope, e.slope, n), p.x, n), q.x, n);
    e.result.x = x;
    e.result.y = ecm_sub(ecm_mul(e.slope, ecm_sub(p.x, x, n), n), p.y, n);
    e.result.infinity = false;
  }
  if (s->trace) {
    DATAMUNGE_TRY(ecm_record(s));
    datamunge_algorithms_ECMTrace* t = s->trace;
    DATAMUNGE_TRY(ecm_reserve((void**)&t->denominators, &s->den_cap, t->denominator_count + 1, sizeof e));
    t->denominators[t->denominator_count++] = e;
  }
  *out = e;
  return DATAMUNGE_OK;
}

/** @brief Right-to-left scalar multiplication k p (stops at a discovered factor). */
static datamunge_status ecm_multiply(ecm_point p, ecm_u k, ecm_u a, ecm_u n, ecm_u* factor, ecm_state* s, size_t curve,
                                     ecm_point* out) {
  DATAMUNGE_TRY(ecm_count(&s->work.multiplications));
  ecm_point r = ecm_identity();
  datamunge_algorithms_ECMAddition e;
  while (k) {
    if (k & 1) {
      DATAMUNGE_TRY(ecm_point_add(n, a, r, p, s, curve, &e));
      r = e.result;
      *factor = e.factor;
      if (*factor) {
        *out = r;
        return DATAMUNGE_OK;
      }
    }
    DATAMUNGE_TRY(ecm_point_add(n, a, p, p, s, curve, &e));
    p = e.result;
    *factor = e.factor;
    if (*factor) {
      *out = r;
      return DATAMUNGE_OK;
    }
    k >>= 1;
  }
  *out = r;
  return DATAMUNGE_OK;
}

/** @brief xorshift64 step. */
static ecm_u ecm_random(ecm_u* state) {
  *state ^= *state << 13;
  *state ^= *state >> 7;
  *state ^= *state << 17;
  return *state;
}

/** @brief Validates search limits. */
static datamunge_status ecm_validate(datamunge_algorithms_ECMOptions o) {
  if (o.bound < 2 || o.bound > 1000000 || o.max_curves > 1000000)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ECM explicit search limits");
  return DATAMUNGE_OK;
}

/** @brief The search after trial division: sieve, then curves. */
static datamunge_status ecm_curves(ecm_u n, ecm_u seed, datamunge_algorithms_ECMOptions o, ecm_state* s,
                                   datamunge_algorithms_ECMAnalysis* out) {
  const size_t slots = (size_t)o.bound + 1;
  char* composite = datamunge_alloc(slots);
  ecm_u* powers = NULL;
  size_t npowers = 0, powers_cap = 0;
  datamunge_status st = DATAMUNGE_OK;
  if (!composite) return DATAMUNGE_NO_MEMORY;
  memset(composite, 0, slots);
  for (ecm_u p = 2; p <= o.bound && st == DATAMUNGE_OK; ++p) {
    if (composite[p]) continue;
    ecm_u power = p;
    while (power <= o.bound / p) power *= p;
    if ((st = ecm_reserve((void**)&powers, &powers_cap, npowers + 1, sizeof *powers)) != DATAMUNGE_OK) break;
    powers[npowers++] = power;
    if (s->trace) {
      datamunge_algorithms_ECMTrace* t = s->trace;
      if ((st = ecm_record(s)) != DATAMUNGE_OK) break;
      if ((st = ecm_reserve((void**)&t->prime_powers, &s->power_cap, t->prime_power_count + 1, sizeof(ecm_u))) !=
          DATAMUNGE_OK)
        break;
      t->prime_powers[t->prime_power_count++] = power;
    }
    for (ecm_u q = p * p; q <= o.bound; q += p) composite[q] = 1;
  }
  datamunge_free(composite);
  ecm_u rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
  for (size_t t = 0; t < o.max_curves && st == DATAMUNGE_OK; ++t) {
    datamunge_algorithms_ECMCurve c;
    memset(&c, 0, sizeof c);
    c.index = t;
    c.initial.x = ecm_random(&rng) % n;
    c.initial.y = ecm_random(&rng) % n;
    c.initial.infinity = false;
    c.final = c.initial;
    c.a = ecm_random(&rng) % n;
    c.b = ecm_sub(ecm_sub(ecm_mul(c.initial.y, c.initial.y, n),
                          ecm_mul(ecm_mul(c.initial.x, c.initial.x, n), c.initial.x, n), n),
                  ecm_mul(c.a, c.initial.x, n), n);
    if ((st = ecm_count(&s->work.curves)) != DATAMUNGE_OK) break;
    const ecm_u disc =
        ecm_addm(ecm_mul(4 % n, ecm_mul(ecm_mul(c.a, c.a, n), c.a, n), n), ecm_mul(27 % n, ecm_mul(c.b, c.b, n), n), n);
    c.discriminant_gcd = ecm_gcd(disc, n);
    if ((st = ecm_count(&s->work.discriminant_gcds)) != DATAMUNGE_OK) break;
    if (c.discriminant_gcd == n) {
      if ((st = ecm_count(&s->work.singular_curves)) != DATAMUNGE_OK) break;
    } else if (c.discriminant_gcd > 1) {
      c.factor = c.discriminant_gcd;
    } else {
      for (size_t k = 0; k < npowers; ++k) {
        if ((st = ecm_multiply(c.final, powers[k], c.a, n, &c.factor, s, t, &c.final)) != DATAMUNGE_OK) break;
        if (c.factor) break;
      }
      if (st != DATAMUNGE_OK) break;
    }
    if (s->trace) {
      datamunge_algorithms_ECMTrace* tr = s->trace;
      if ((st = ecm_record(s)) != DATAMUNGE_OK) break;
      if ((st = ecm_reserve((void**)&tr->curves, &s->curve_cap, tr->curve_count + 1, sizeof c)) != DATAMUNGE_OK) break;
      tr->curves[tr->curve_count++] = c;
    }
    if (c.factor > 1 && c.factor < n) {
      out->factor = c.factor;
      out->proper = true;
      break;
    }
  }
  datamunge_free(powers);
  return st;
}

/** @brief One complete bounded search. */
static datamunge_status ecm_run(ecm_u n, ecm_u seed, datamunge_algorithms_ECMOptions o, ecm_state* s,
                                datamunge_algorithms_ECMAnalysis* out) {
  memset(out, 0, sizeof *out);
  out->n = n;
  out->seed = seed;
  out->options = o;
  out->factor = n;
  datamunge_status st = DATAMUNGE_OK;
  if (n > 1) {
    static const ecm_u small[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47};
    bool found = false;
    for (size_t i = 0; i < sizeof small / sizeof small[0]; ++i) {
      if ((st = ecm_count(&s->work.trial_divisions)) != DATAMUNGE_OK) break;
      if (n % small[i] == 0) {
        out->factor = small[i];
        out->proper = small[i] < n;
        found = true;
        break;
      }
    }
    if (st == DATAMUNGE_OK && !found && o.max_curves != 0) st = ecm_curves(n, seed, o, s, out);
  }
  out->work = s->work;
  return st;
}

/** @brief Checks a normalized point lies on the curve. */
static datamunge_status ecm_on_curve(ecm_u n, ecm_u a, ecm_u b, ecm_point p) {
  if (p.infinity) return DATAMUNGE_OK;
  if (p.x >= n || p.y >= n ||
      ecm_mul(p.y, p.y, n) != ecm_addm(ecm_addm(ecm_mul(ecm_mul(p.x, p.x, n), p.x, n), ecm_mul(a, p.x, n), n), b, n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ECM normalized on-curve point required");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_ecm_add(uint64_t n, uint64_t a, uint64_t b, datamunge_algorithms_ECMPoint left,
                                              datamunge_algorithms_ECMPoint right,
                                              datamunge_algorithms_ECMAddition* out) {
  if (n < 2 || a >= n || b >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ECM modulus/coefficient range");
  DATAMUNGE_TRY(ecm_on_curve(n, a, b, left));
  DATAMUNGE_TRY(ecm_on_curve(n, a, b, right));
  ecm_state s;
  memset(&s, 0, sizeof s);
  return ecm_point_add(n, a, left, right, &s, 0, out);
}

datamunge_status datamunge_algorithms_lenstra_ecm_analyze(uint64_t n, uint64_t seed,
                                                          datamunge_algorithms_ECMOptions options,
                                                          datamunge_algorithms_ECMAnalysis* out) {
  DATAMUNGE_TRY(ecm_validate(options));
  ecm_state s;
  memset(&s, 0, sizeof s);
  return ecm_run(n, seed, options, &s, out);
}

datamunge_status datamunge_algorithms_lenstra_ecm_trace(uint64_t n, uint64_t seed,
                                                        datamunge_algorithms_ECMOptions options, size_t max_entries,
                                                        datamunge_algorithms_ECMTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(ecm_validate(options));
  ecm_state s;
  memset(&s, 0, sizeof s);
  s.trace = out;
  s.cap = max_entries;
  const datamunge_status st = ecm_run(n, seed, options, &s, &out->analysis);
  if (st != DATAMUNGE_OK) datamunge_algorithms_ECMTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_ecm_hasse_smoothness(uint32_t prime, uint32_t bound,
                                                           datamunge_algorithms_ECMHasseStudy* out) {
  if (prime < 2 || prime > 1000000 || bound < 2 || bound > 1000000)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ECM small-prime interval domain");
  for (uint32_t d = 2; d <= prime / d; ++d)
    if (prime % d == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ECM Hasse prime required");
  uint32_t radius = 0;
  while ((radius + 1) * (radius + 1) <= 4 * prime) ++radius;
  memset(out, 0, sizeof *out);
  out->prime = prime;
  out->bound = bound;
  out->lower = prime + 1 - radius;
  out->upper = prime + 1 + radius;
  for (uint32_t k = out->lower; k <= out->upper; ++k) {
    uint32_t remaining = k;
    bool smooth = true;
    for (uint32_t d = 2; d <= remaining / d; ++d)
      while (remaining % d == 0) {
        if (d > bound) smooth = false;
        remaining /= d;
      }
    if (remaining > bound) smooth = false;
    if (smooth) ++out->smooth;
    ++out->total;
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_ECMTrace_free(datamunge_algorithms_ECMTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->prime_powers);
  datamunge_free(trace->curves);
  datamunge_free(trace->denominators);
  memset(trace, 0, sizeof *trace);
}
