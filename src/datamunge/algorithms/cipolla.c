/** @file cipolla.c
 *  @brief Shared full-range Cipolla search/powering with reduced sums, safe signed return and records.
 */
#include <datamunge/algorithms/cipolla.h>
#include <datamunge/algorithms/miller_rabin.h>
#include <datamunge/base/alloc.h>

#include "../base/platform/int128.h"

#include <limits.h>
#include <stdint.h>
#include <string.h>

/** @brief Increments a work counter without wrapping. */
static datamunge_status count(size_t* value) {
  if (*value == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "Cipolla: work counter overflow");
  ++*value;
  return DATAMUNGE_OK;
}

/** @brief Validates the prime modulus. */
static datamunge_status validate(uint64_t p) {
  if (!datamunge_algorithms_is_probable_prime(p))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Cipolla: modulus must be prime");
  return DATAMUNGE_OK;
}

/** @brief Counted exact modular product. */
static datamunge_status product(uint64_t a, uint64_t b, uint64_t p, size_t* counter, uint64_t* out) {
  DATAMUNGE_TRY(count(counter));
  *out = datamunge_mulmod64(a, b, p);
  return DATAMUNGE_OK;
}

/** @brief (a + b) mod p for canonical a, b (exact, no wraparound). */
static uint64_t add(uint64_t a, uint64_t b, uint64_t p) {
  const uint64_t s = a + b;
  return (s < a || s >= p) ? s - p : s;
}

/** @brief (a - b) mod p for canonical a, b. */
static uint64_t subtract(uint64_t a, uint64_t b, uint64_t p) { return a >= b ? a - b : p - (b - a); }

/** @brief Counted right-to-left powering, including the closing square. */
static datamunge_status power(uint64_t base, uint64_t exponent, uint64_t p, size_t* counter, uint64_t* out) {
  uint64_t result = 1;
  while (exponent) {
    if (exponent & 1) DATAMUNGE_TRY(product(result, base, p, counter, &result));
    DATAMUNGE_TRY(product(base, base, p, counter, &base));
    exponent >>= 1;
  }
  *out = result;
  return DATAMUNGE_OK;
}

/** @brief Per-call caps and counts. */
typedef struct Context {
  datamunge_algorithms_CipollaOptions options; /**< Caps. */
  datamunge_algorithms_CipollaWork work;       /**< Counts. */
  size_t extension_products;                   /**< Pair operations admitted. */
} Context;

/** @brief Admits one auxiliary candidate. */
static datamunge_status admit_candidate(Context* c) {
  if (c->options.max_candidates && c->work.candidate_tests == c->options.max_candidates)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Cipolla: candidate cap exhausted");
  return count(&c->work.candidate_tests);
}

/** @brief Admits one pair multiplication or square. */
static datamunge_status admit_extension(Context* c, bool square) {
  if (c->options.max_extension_products && c->extension_products == c->options.max_extension_products)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Cipolla: extension-product cap exhausted");
  DATAMUNGE_TRY(count(&c->extension_products));
  return count(square ? &c->work.extension_base_squares : &c->work.extension_result_products);
}

/** @brief Pair product with five counted scalar products. */
static datamunge_status multiply(datamunge_algorithms_CipollaElement a, datamunge_algorithms_CipollaElement b,
                                 uint64_t w, uint64_t p, Context* c, datamunge_algorithms_CipollaElement* out) {
  size_t* counter = &c->work.extension_scalar_products;
  uint64_t xx, yy, wyy, xy, yx;
  DATAMUNGE_TRY(product(a.x, b.x, p, counter, &xx));
  DATAMUNGE_TRY(product(a.y, b.y, p, counter, &yy));
  DATAMUNGE_TRY(product(yy, w, p, counter, &wyy));
  DATAMUNGE_TRY(product(a.x, b.y, p, counter, &xy));
  DATAMUNGE_TRY(product(b.x, a.y, p, counter, &yx));
  out->x = add(xx, wyy, p);
  out->y = add(xy, yx, p);
  return DATAMUNGE_OK;
}

/** @brief Both roots and a representable legacy root. */
static datamunge_algorithms_CipollaResult roots(uint64_t root, uint64_t p) {
  datamunge_algorithms_CipollaResult r;
  const uint64_t other = root ? p - root : 0;
  const uint64_t limit = (uint64_t)LLONG_MAX;
  r.exists = true;
  r.root = root;
  r.other_root = other;
  r.legacy_root = (long long)(root <= limit ? root : other);
  return r;
}

/** @brief The default (unsolved) result. */
static datamunge_algorithms_CipollaResult no_root(void) {
  datamunge_algorithms_CipollaResult r = {false, 0, 0, -1};
  return r;
}

/** @brief Appends one item to a growable array. */
static datamunge_status push(void** data, size_t* size, size_t* cap, const void* item, size_t elem) {
  if (*size == *cap) {
    const size_t next = *cap ? *cap * 2 : 8;
    void* grown = datamunge_realloc(*data, next * elem);
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "Cipolla: out of memory");
    *data = grown;
    *cap = next;
  }
  memcpy((char*)*data + *size * elem, item, elem);
  ++*size;
  return DATAMUNGE_OK;
}

/** @brief One checked solve; records candidates and steps when @p record. */
static datamunge_status run(uint64_t input_n, uint64_t p, datamunge_algorithms_CipollaOptions options, bool record,
                            datamunge_algorithms_CipollaTrace* out) {
  Context context;
  memset(&context, 0, sizeof context);
  context.options = options;
  memset(out, 0, sizeof *out);
  out->result = no_root();
  DATAMUNGE_TRY(count(&context.work.primality_checks));
  DATAMUNGE_TRY(validate(p));
  out->input_n = input_n;
  out->prime = p;
  out->normalized_n = input_n % p;
  const uint64_t n = out->normalized_n;
  if (p == 2) {
    out->path = DATAMUNGE_ALGORITHMS_CIPOLLA_PATH_BINARY_FIELD;
    out->result = roots(n, p);
    out->work = context.work;
    return DATAMUNGE_OK;
  }
  if (!n) {
    out->path = DATAMUNGE_ALGORITHMS_CIPOLLA_PATH_ZERO;
    out->result = roots(0, p);
    out->work = context.work;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(power(n, (p - 1) / 2, p, &context.work.residue_power_products, &out->residue_euler));
  if (out->residue_euler != 1) {
    out->path = DATAMUNGE_ALGORITHMS_CIPOLLA_PATH_NON_RESIDUE;
    out->work = context.work;
    return DATAMUNGE_OK;
  }
  out->path = DATAMUNGE_ALGORITHMS_CIPOLLA_PATH_EXTENSION;
  uint64_t a = 1, w = 0;
  size_t candidate_cap = 0, step_cap = 0;
  datamunge_status s = DATAMUNGE_OK;
  for (;;) {
    uint64_t sq, euler;
    if ((s = admit_candidate(&context)) != DATAMUNGE_OK) goto fail;
    if ((s = product(a, a, p, &context.work.candidate_squares, &sq)) != DATAMUNGE_OK) goto fail;
    w = subtract(sq, n, p);
    if ((s = power(w, (p - 1) / 2, p, &context.work.candidate_power_products, &euler)) != DATAMUNGE_OK) goto fail;
    if (record) {
      const datamunge_algorithms_CipollaCandidate cand = {a, w, euler};
      if ((s = push((void**)&out->candidates, &out->candidate_count, &candidate_cap, &cand, sizeof cand)) !=
          DATAMUNGE_OK)
        goto fail;
    }
    if (euler == p - 1) break;
    a = a == p - 1 ? 0 : a + 1;
    if (a == 1) {
      s = datamunge_error(DATAMUNGE_LOGIC_ERROR, "Cipolla: no nonresidue auxiliary in a validated field");
      goto fail;
    }
  }
  out->a = a;
  out->w = w;
  {
    datamunge_algorithms_CipollaElement result = {1, 0}, base = {a, 1};
    uint64_t exponent = p / 2 + 1;
    while (exponent) {
      datamunge_algorithms_CipollaPowerStep step;
      memset(&step, 0, sizeof step);
      step.remaining_exponent = exponent;
      step.result_before = result;
      step.base_before = base;
      step.multiplied = (exponent & 1) != 0;
      if (step.multiplied) {
        if ((s = admit_extension(&context, false)) != DATAMUNGE_OK) goto fail;
        if ((s = multiply(result, base, w, p, &context, &result)) != DATAMUNGE_OK) goto fail;
      }
      if ((s = admit_extension(&context, true)) != DATAMUNGE_OK) goto fail;
      if ((s = multiply(base, base, w, p, &context, &base)) != DATAMUNGE_OK) goto fail;
      step.result_after = result;
      step.base_after = base;
      if (record && (s = push((void**)&out->steps, &out->step_count, &step_cap, &step, sizeof step)) != DATAMUNGE_OK)
        goto fail;
      exponent >>= 1;
    }
    uint64_t check;
    if ((s = product(result.x, result.x, p, &context.work.verification_products, &check)) != DATAMUNGE_OK) goto fail;
    if (result.y != 0 || check != n) {
      s = datamunge_error(DATAMUNGE_LOGIC_ERROR, "Cipolla: final extension root invariant failed");
      goto fail;
    }
    out->final_element = result;
    out->result = roots(result.x, p);
  }
  out->work = context.work;
  return DATAMUNGE_OK;
fail:
  datamunge_algorithms_CipollaTrace_free(out);
  return s;
}

void datamunge_algorithms_CipollaTrace_free(datamunge_algorithms_CipollaTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->candidates);
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_cipolla_sqrt(uint64_t n, uint64_t p, long long* out) {
  datamunge_algorithms_CipollaTrace t;
  const datamunge_algorithms_CipollaOptions none = {0, 0};
  DATAMUNGE_TRY(run(n, p, none, false, &t));
  *out = t.result.legacy_root;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cipolla_sqrt_result(uint64_t n, uint64_t p,
                                                          datamunge_algorithms_CipollaOptions options,
                                                          datamunge_algorithms_CipollaResult* out) {
  datamunge_algorithms_CipollaTrace t;
  DATAMUNGE_TRY(run(n, p, options, false, &t));
  *out = t.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cipolla_sqrt_trace(uint64_t n, uint64_t p,
                                                         datamunge_algorithms_CipollaOptions options,
                                                         datamunge_algorithms_CipollaTrace* out) {
  return run(n, p, options, true, out);
}

datamunge_status datamunge_algorithms_cipolla_root_satisfies(uint64_t n, uint64_t p, uint64_t root, bool* out) {
  DATAMUNGE_TRY(validate(p));
  root %= p;
  *out = datamunge_mulmod64(root, root, p) == n % p;
  return DATAMUNGE_OK;
}
