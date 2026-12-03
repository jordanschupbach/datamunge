/** @file shamir_secret_sharing.c
 *  @brief Prime-field Shamir evaluation and interpolation (see shamir_secret_sharing.h). */
#include <datamunge/algorithms/miller_rabin.h>
#include <datamunge/algorithms/modular_exponentiation.h>
#include <datamunge/algorithms/shamir_secret_sharing.h>
#include <datamunge/base/alloc.h>

#include <string.h>

#include "../base/platform/int128.h"
#include "../base/u64map.h"

static datamunge_status admit(size_t used, size_t n, size_t cap) {
  if (n > SIZE_MAX - used || (cap && (used > cap || n > cap - used)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Shamir: capacity/policy");
  return DATAMUNGE_OK;
}

/** @brief (a + b) mod p for reduced a, b (exact, no wrap). */
static uint64_t add(uint64_t a, uint64_t b, uint64_t p) {
  const uint64_t s = a + b;
  return (s < a || s >= p) ? s - p : s;
}

static uint64_t sub(uint64_t a, uint64_t b, uint64_t p) { return a >= b ? a - b : p - (b - a); }

static uint64_t mulmod(uint64_t a, uint64_t b, uint64_t p) { return datamunge_mulmod64(a, b, p); }

static uint64_t powmod(uint64_t a, uint64_t e, uint64_t p) {
  uint64_t r = 0;
  (void)datamunge_algorithms_mod_pow(a, e, p, &r);
  return r;
}

static datamunge_status validate(const datamunge_algorithms_SecretShare* s, size_t count, uint64_t p) {
  if (!datamunge_algorithms_is_probable_prime(p) || count == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Shamir: prime and nonempty observations required");
  datamunge_u64map seen;
  datamunge_u64map_init(&seen);
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < count && st == DATAMUNGE_OK; ++i) {
    if (!s[i].x || s[i].x >= p || s[i].y >= p) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Shamir: invalid/duplicate field observation");
      break;
    }
    size_t existing = 0;
    int inserted = 0;
    st = datamunge_u64map_emplace(&seen, s[i].x, i, &existing, &inserted);
    if (st == DATAMUNGE_OK && !inserted)
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Shamir: invalid/duplicate field observation");
  }
  datamunge_u64map_free(&seen);
  return st;
}

static datamunge_status product(uint64_t a, uint64_t b, uint64_t p, size_t* used,
                                const datamunge_algorithms_ShamirOptions* o, uint64_t* out) {
  DATAMUNGE_TRY(admit(*used, 1, o->max_products));
  ++*used;
  *out = mulmod(a, b, p);
  return DATAMUNGE_OK;
}

static size_t bit_width(uint64_t x) {
  size_t w = 0;
  while (x) {
    ++w;
    x >>= 1;
  }
  return w;
}

static size_t popcount(uint64_t x) {
  size_t c = 0;
  while (x) {
    x &= x - 1;
    ++c;
  }
  return c;
}

static datamunge_status inverse(uint64_t value, uint64_t p, size_t* used, size_t* inverse_used,
                                const datamunge_algorithms_ShamirOptions* o, uint64_t* out) {
  const uint64_t exponent = p - 2;
  DATAMUNGE_TRY(admit(*used, bit_width(exponent) + popcount(exponent), o->max_products));
  datamunge_algorithms_ModPowTrace r;
  DATAMUNGE_TRY(datamunge_algorithms_mod_pow_trace(value, exponent, p, 64, &r));
  *used += r.work.products;
  *inverse_used += r.work.products;
  *out = r.result;
  return DATAMUNGE_OK;
}

datamunge_algorithms_ShamirOptions datamunge_algorithms_ShamirOptions_default(void) {
  datamunge_algorithms_ShamirOptions o;
  o.max_shares = 1000000;
  o.max_coefficients = 1024;
  o.max_products = 20000000;
  o.max_trace_entries = 1000000;
  return o;
}

void datamunge_algorithms_ShamirSplitRun_free(datamunge_algorithms_ShamirSplitRun* run) {
  if (!run) return;
  datamunge_free(run->shares);
  datamunge_free(run->coefficients);
  datamunge_free(run->steps);
  memset(run, 0, sizeof *run);
}

void datamunge_algorithms_ShamirCombineRun_free(datamunge_algorithms_ShamirCombineRun* run) {
  if (!run) return;
  datamunge_free(run->terms);
  memset(run, 0, sizeof *run);
}

static void* alloc_array(size_t count, size_t elem) {
  if (count == 0) return NULL;
  if (count > SIZE_MAX / elem) return NULL;
  return datamunge_alloc(count * elem);
}

static datamunge_status split(uint64_t secret, unsigned n, const uint64_t* c, size_t cn, uint64_t p,
                              const datamunge_algorithms_ShamirOptions* o, bool capture,
                              datamunge_algorithms_ShamirSplitRun* out) {
  DATAMUNGE_TRY(admit(0, n, o->max_shares));
  DATAMUNGE_TRY(admit(0, cn, o->max_coefficients));
  if (cn == SIZE_MAX || cn + 1 > n || n >= p || secret >= p || !datamunge_algorithms_is_probable_prime(p))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Shamir: prime/threshold/secret");
  for (size_t j = 0; j < cn; ++j)
    if (c[j] >= p) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Shamir: coefficient outside field");
  if (n && cn > SIZE_MAX / n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Shamir: term geometry");
  const size_t terms = (size_t)n * cn;
  if (terms > SIZE_MAX / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Shamir: work geometry");
  DATAMUNGE_TRY(admit(0, 2 * terms, o->max_products));
  if (capture) DATAMUNGE_TRY(admit(cn, terms, o->max_trace_entries));
  if (n) {
    out->shares = (datamunge_algorithms_SecretShare*)alloc_array(n, sizeof(datamunge_algorithms_SecretShare));
    if (!out->shares) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  if (capture) {
    if (cn) {
      out->coefficients = (uint64_t*)alloc_array(cn, sizeof(uint64_t));
      if (!out->coefficients) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
      memcpy(out->coefficients, c, cn * sizeof(uint64_t));
      out->coefficient_count = cn;
    }
    if (terms) {
      out->steps = (datamunge_algorithms_ShamirEvaluation*)alloc_array(terms, sizeof(datamunge_algorithms_ShamirEvaluation));
      if (!out->steps) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    }
  }
  for (size_t i = 0; i < n; ++i) {
    const uint64_t x = i + 1;
    uint64_t y = secret, power = 1;
    for (size_t j = 0; j < cn; ++j) {
      DATAMUNGE_TRY(product(power, x, p, &out->modular_products, o, &power));
      uint64_t term;
      DATAMUNGE_TRY(product(c[j], power, p, &out->modular_products, o, &term));
      const uint64_t before = y;
      y = add(y, term, p);
      if (capture) {
        datamunge_algorithms_ShamirEvaluation* e = &out->steps[out->step_count++];
        e->share_index = i;
        e->degree = j + 1;
        e->power = power;
        e->coefficient = c[j];
        e->before = before;
        e->term = term;
        e->after = y;
      }
    }
    out->shares[out->share_count].x = x;
    out->shares[out->share_count].y = y;
    ++out->share_count;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_shamir_split_run(uint64_t secret, unsigned n, const uint64_t* coeffs,
                                                       size_t coeff_count, uint64_t prime,
                                                       const datamunge_algorithms_ShamirOptions* options, bool capture,
                                                       datamunge_algorithms_ShamirSplitRun* out) {
  const datamunge_algorithms_ShamirOptions defaults = datamunge_algorithms_ShamirOptions_default();
  datamunge_algorithms_ShamirSplitRun r;
  memset(&r, 0, sizeof r);
  const datamunge_status st = split(secret, n, coeffs, coeff_count, prime, options ? options : &defaults, capture, &r);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_ShamirSplitRun_free(&r);
    memset(out, 0, sizeof *out);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}

static datamunge_status combine(const datamunge_algorithms_SecretShare* s, size_t count, uint64_t p,
                                const datamunge_algorithms_ShamirOptions* o, bool capture,
                                datamunge_algorithms_ShamirCombineRun* out) {
  DATAMUNGE_TRY(admit(0, count, o->max_shares));
  DATAMUNGE_TRY(validate(s, count, p));
  if (capture) {
    DATAMUNGE_TRY(admit(0, count, o->max_trace_entries));
    out->terms = (datamunge_algorithms_ShamirTerm*)alloc_array(count, sizeof(datamunge_algorithms_ShamirTerm));
    if (!out->terms) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  for (size_t i = 0; i < count; ++i) {
    uint64_t num = 1, den = 1;
    for (size_t j = 0; j < count; ++j)
      if (i != j) {
        DATAMUNGE_TRY(product(num, s[j].x, p, &out->modular_products, o, &num));
        DATAMUNGE_TRY(product(den, sub(s[j].x, s[i].x, p), p, &out->modular_products, o, &den));
      }
    uint64_t inv, basis, term;
    DATAMUNGE_TRY(inverse(den, p, &out->modular_products, &out->inverse_products, o, &inv));
    DATAMUNGE_TRY(product(num, inv, p, &out->modular_products, o, &basis));
    DATAMUNGE_TRY(product(s[i].y, basis, p, &out->modular_products, o, &term));
    out->secret = add(out->secret, term, p);
    if (capture) {
      datamunge_algorithms_ShamirTerm* t = &out->terms[out->term_count++];
      t->index = i;
      t->numerator = num;
      t->denominator = den;
      t->inverse = inv;
      t->basis = basis;
      t->term = term;
      t->partial = out->secret;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_shamir_combine_run(const datamunge_algorithms_SecretShare* shares, size_t count,
                                                         uint64_t prime, const datamunge_algorithms_ShamirOptions* options,
                                                         bool capture, datamunge_algorithms_ShamirCombineRun* out) {
  const datamunge_algorithms_ShamirOptions defaults = datamunge_algorithms_ShamirOptions_default();
  datamunge_algorithms_ShamirCombineRun r;
  memset(&r, 0, sizeof r);
  const datamunge_status st = combine(shares, count, prime, options ? options : &defaults, capture, &r);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_ShamirCombineRun_free(&r);
    memset(out, 0, sizeof *out);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_shamir_quadratic_completion(const datamunge_algorithms_SecretShare* s, size_t count,
                                                                  uint64_t candidate, uint64_t p, uint64_t out[2]) {
  if (count != 2 || candidate >= p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "Shamir completion: two observations and field candidate required");
  DATAMUNGE_TRY(validate(s, count, p));
  const uint64_t r1 = mulmod(sub(s[0].y, candidate, p), powmod(s[0].x, p - 2, p), p),
                 r2 = mulmod(sub(s[1].y, candidate, p), powmod(s[1].x, p - 2, p), p);
  const uint64_t a2 = mulmod(sub(r2, r1, p), powmod(sub(s[1].x, s[0].x, p), p - 2, p), p),
                 a1 = sub(r1, mulmod(a2, s[0].x, p), p);
  out[0] = a1;
  out[1] = a2;
  return DATAMUNGE_OK;
}
