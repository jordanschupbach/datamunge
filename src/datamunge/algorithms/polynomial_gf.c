/** @file polynomial_gf.c
 *  @brief Checked prime-field polynomial arithmetic, Chien search and Cantor-Zassenhaus (C port of
 *  polynomial_gf.cpp; the C++ API in polynomial_gf.hpp wraps this file).
 *
 *  Every kernel keeps the exact operation order, records and work counters of the former C++ code.
 *  Polynomials are owned (coefficients, size) pairs; every function that produces a polynomial
 *  replaces its output only after computing it, so an output may alias an input.
 */
#include <datamunge/algorithms/miller_rabin.h>
#include <datamunge/algorithms/polynomial_gf.h>
#include <datamunge/base/alloc.h>
#include <datamunge/base/status.h>

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "../base/platform/int128.h"

typedef datamunge_algorithms_GFPoly poly;

static const int64_t gf_one_coefficients[1] = {1};
static const int64_t gf_x_coefficients[2]   = {0, 1};
/* Read-only constants 1 and x (never written through). */
static const poly gf_one = {(int64_t*)gf_one_coefficients, 1};
static const poly gf_x   = {(int64_t*)gf_x_coefficients, 2};

/* ---- errors and counters ---------------------------------------------------------------------- */

static datamunge_status gf_no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "GF polynomial: out of memory"); }

static datamunge_status gf_length(const char* message) { return datamunge_error(DATAMUNGE_LENGTH_ERROR, "%s", message); }

static datamunge_status gf_invalid(const char* message) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message);
}

/* Checked addition to a work counter (unchanged on overflow). */
static datamunge_status gf_count(size_t* value, size_t amount) {
  if (amount > SIZE_MAX - *value)
    return datamunge_error(DATAMUNGE_OVERFLOW, "GF polynomial: work count overflow");
  *value += amount;
  return DATAMUNGE_OK;
}

/* Validates a signed prime modulus with the deterministic 64-bit Miller-Rabin test. */
static datamunge_status gf_field(int64_t p) {
  if (p < 2 || !datamunge_algorithms_is_probable_prime((uint64_t)p))
    return gf_invalid("GF polynomial: modulus must be prime");
  return DATAMUNGE_OK;
}

/* Ensures room for element @p count of a growable array whose capacity is implied by its count
 * (powers of two). */
static datamunge_status gf_push_slot(void** data, size_t count, size_t element) {
  if (count && (count & (count - 1))) return DATAMUNGE_OK;
  const size_t capacity = count ? count * 2 : 1;
  if (capacity < count || capacity > SIZE_MAX / element) return gf_no_memory();
  void* grown = datamunge_realloc(*data, capacity * element);
  if (!grown) return gf_no_memory();
  *data = grown;
  return DATAMUNGE_OK;
}

/* ---- scalar field arithmetic ------------------------------------------------------------------ */

/* Residue of an arbitrary signed value in [0,p). */
static int64_t gf_mod(int64_t a, int64_t p) {
  a %= p;
  return a < 0 ? a + p : a;
}

/* Sum of residues in [0,p) modulo p (the sum fits in 64 unsigned bits). */
static int64_t gf_add(int64_t a, int64_t b, int64_t p) {
  return (int64_t)(((uint64_t)a + (uint64_t)b) % (uint64_t)p);
}

/* Product of residues in [0,p) modulo p through a 128-bit product. */
static int64_t gf_mul(int64_t a, int64_t b, int64_t p) {
  return (int64_t)datamunge_mulmod64((uint64_t)a, (uint64_t)b, (uint64_t)p);
}

/* Binary power a^e mod p without counting. */
static int64_t gf_power(int64_t a, uint64_t e, int64_t p) {
  int64_t value = 1;
  a             = gf_mod(a, p);
  while (e) {
    if (e & 1) value = gf_mul(value, a, p);
    e >>= 1;
    if (e) a = gf_mul(a, a, p);
  }
  return value;
}

/* Binary power a^e mod p counting every modular product in @p products. */
static datamunge_status gf_power_counted(int64_t a, uint64_t e, int64_t p, size_t* products, int64_t* out) {
  int64_t value = 1;
  a             = gf_mod(a, p);
  while (e) {
    if (e & 1) {
      value = gf_mul(value, a, p);
      DATAMUNGE_TRY(gf_count(products, 1));
    }
    e >>= 1;
    if (e) {
      a = gf_mul(a, a, p);
      DATAMUNGE_TRY(gf_count(products, 1));
    }
  }
  *out = value;
  return DATAMUNGE_OK;
}

/* ---- owned polynomials ------------------------------------------------------------------------ */

static void gf_release(poly* f) {
  datamunge_free(f->coefficients);
  f->coefficients = NULL;
  f->size         = 0;
}

/* Replaces *dst by *src (taking ownership) and empties *src. */
static void gf_move(poly* dst, poly* src) {
  if (dst == src) return;
  gf_release(dst);
  *dst              = *src;
  src->coefficients = NULL;
  src->size         = 0;
}

/* Fresh zero-filled storage of @p n coefficients written into *out (which must hold nothing). */
static datamunge_status gf_new(poly* out, size_t n) {
  out->coefficients = NULL;
  out->size         = 0;
  if (!n) return DATAMUNGE_OK;
  out->coefficients = (int64_t*)datamunge_calloc(n, sizeof(int64_t));
  if (!out->coefficients) return gf_no_memory();
  out->size = n;
  return DATAMUNGE_OK;
}

/* Replaces *out by a copy of *src (untrimmed). */
static datamunge_status gf_copy(poly* out, const poly* src) {
  poly copy;
  DATAMUNGE_TRY(gf_new(&copy, src->size));
  if (src->size) memcpy(copy.coefficients, src->coefficients, src->size * sizeof(int64_t));
  gf_move(out, &copy);
  return DATAMUNGE_OK;
}

/* Removes trailing zero residues; an emptied polynomial releases its storage. */
static void gf_trim(poly* f) {
  while (f->size && !f->coefficients[f->size - 1]) --f->size;
  if (!f->size) gf_release(f);
}

static bool gf_is_one(const poly* f) { return f->size == 1 && f->coefficients[0] == 1; }

/* Replaces *out by @p f reduced into [0,p) and trimmed. */
static datamunge_status gf_reduce(const int64_t* f, size_t n, int64_t p, poly* out) {
  poly r;
  DATAMUNGE_TRY(gf_new(&r, n));
  for (size_t i = 0; i < n; ++i) r.coefficients[i] = gf_mod(f[i], p);
  gf_trim(&r);
  gf_move(out, &r);
  return DATAMUNGE_OK;
}

/* Replaces *out by a-b for normalized operands. */
static datamunge_status gf_sub(const poly* a, const poly* b, int64_t p, poly* out) {
  poly r;
  DATAMUNGE_TRY(gf_new(&r, a->size < b->size ? b->size : a->size));
  if (a->size) memcpy(r.coefficients, a->coefficients, a->size * sizeof(int64_t));
  for (size_t i = 0; i < b->size; ++i) r.coefficients[i] = gf_mod(r.coefficients[i] - b->coefficients[i], p);
  gf_trim(&r);
  gf_move(out, &r);
  return DATAMUNGE_OK;
}

/* Replaces *out by the schoolbook product of normalized operands. */
static datamunge_status gf_multiply(const poly* a, const poly* b, int64_t p, poly* out) {
  poly r = {NULL, 0};
  if (!a->size || !b->size) {
    gf_move(out, &r);
    return DATAMUNGE_OK;
  }
  if (a->size > SIZE_MAX - (b->size - 1)) return gf_length("GF polynomial: product size overflow");
  DATAMUNGE_TRY(gf_new(&r, a->size + (b->size - 1)));
  for (size_t i = 0; i < a->size; ++i)
    if (a->coefficients[i])
      for (size_t j = 0; j < b->size; ++j)
        r.coefficients[i + j] =
            gf_add(r.coefficients[i + j], gf_mul(a->coefficients[i], b->coefficients[j], p), p);
  gf_trim(&r);
  gf_move(out, &r);
  return DATAMUNGE_OK;
}

static void gf_division_step_free(datamunge_algorithms_PolynomialDivisionStep* s) {
  gf_release(&s->before);
  gf_release(&s->after);
  gf_release(&s->quotient);
}

/* Long division of normalized @p a_in by normalized nonzero @p b. With @p trace, records the
 * normalized inputs, inverse, updates and every cancellation under @p options. The quotient and
 * remainder replace *q_out / *r_out when those are non-NULL. */
static datamunge_status gf_divide(const poly* a_in, const poly* b, int64_t p,
                                  datamunge_algorithms_PolynomialDivisionTrace* trace,
                                  const datamunge_algorithms_PolynomialDivisionOptions* options, poly* q_out,
                                  poly* r_out) {
  datamunge_status st                              = DATAMUNGE_OK;
  poly a                                           = {NULL, 0};
  poly quotient                                    = {NULL, 0};
  datamunge_algorithms_PolynomialDivisionStep step = {0, 0, {NULL, 0}, {NULL, 0}, {NULL, 0}};
  size_t entries                                   = 0;
  if (trace) {
    if (a_in->size > SIZE_MAX - b->size) return gf_length("polynomial division history size");
    entries = a_in->size + b->size;
    if (options->max_trace_entries && entries > options->max_trace_entries)
      return gf_length("polynomial division history cap");
    DATAMUNGE_TRY(gf_copy(&trace->dividend, a_in));
    DATAMUNGE_TRY(gf_copy(&trace->divisor, b));
  }
  DATAMUNGE_TRY(gf_copy(&a, a_in));
  if (a.size < b->size) goto done;
  if ((st = gf_new(&quotient, a.size - b->size + 1)) != DATAMUNGE_OK) goto fail;
  const int64_t inverse = gf_power(b->coefficients[b->size - 1], (uint64_t)(p - 2), p);
  if (trace) {
    trace->has_inverse     = true;
    trace->leading_inverse = inverse;
  }
  while (a.size && a.size >= b->size) {
    if (trace && options->max_steps && trace->step_count >= options->max_steps) {
      st = gf_length("polynomial division step cap");
      goto fail;
    }
    const size_t shift        = a.size - b->size;
    const int64_t coefficient = gf_mul(a.coefficients[a.size - 1], inverse, p);
    step.shift                = shift;
    step.coefficient          = coefficient;
    if (trace) {
      size_t cost          = 1;
      const size_t amounts[2] = {a.size, quotient.size};
      for (int k = 0; k < 2; ++k) {
        if (amounts[k] > SIZE_MAX - cost) {
          st = gf_length("polynomial history size");
          goto fail;
        }
        cost += amounts[k];
      }
      if (cost > SIZE_MAX - entries || (options->max_trace_entries && (entries > options->max_trace_entries ||
                                                                       cost > options->max_trace_entries - entries))) {
        st = gf_length("polynomial history cap");
        goto fail;
      }
      entries += cost;
      if ((st = gf_copy(&step.before, &a)) != DATAMUNGE_OK) goto fail;
    }
    quotient.coefficients[shift] = coefficient;
    for (size_t i = 0; i < b->size; ++i) {
      if (trace && (st = gf_count(&trace->coefficient_updates, 1)) != DATAMUNGE_OK) goto fail;
      a.coefficients[i + shift] =
          gf_mod(a.coefficients[i + shift] - gf_mul(coefficient, b->coefficients[i], p), p);
    }
    gf_trim(&a);
    if (trace) {
      if (a.size > SIZE_MAX - entries || (options->max_trace_entries && (entries > options->max_trace_entries ||
                                                                        a.size > options->max_trace_entries - entries))) {
        st = gf_length("polynomial history cap");
        goto fail;
      }
      entries += a.size;
      if ((st = gf_copy(&step.after, &a)) != DATAMUNGE_OK) goto fail;
      if ((st = gf_copy(&step.quotient, &quotient)) != DATAMUNGE_OK) goto fail;
      if ((st = gf_push_slot((void**)&trace->steps, trace->step_count, sizeof(step))) != DATAMUNGE_OK) goto fail;
      trace->steps[trace->step_count++] = step;
      step.before.coefficients = step.after.coefficients = step.quotient.coefficients = NULL;
      step.before.size = step.after.size = step.quotient.size = 0;
    }
  }
  gf_trim(&quotient);
done:
  if (q_out) gf_move(q_out, &quotient);
  if (r_out) gf_move(r_out, &a);
  gf_release(&quotient);
  gf_release(&a);
  return DATAMUNGE_OK;
fail:
  gf_division_step_free(&step);
  gf_release(&quotient);
  gf_release(&a);
  return st;
}

/* Replaces *out by a mod m (m normalized nonzero). */
static datamunge_status gf_remainder(const poly* a, const poly* m, int64_t p, poly* out) {
  return gf_divide(a, m, p, NULL, NULL, NULL, out);
}

/* Divides a normalized polynomial by its leading coefficient in place (zero stays zero). */
static void gf_monic(poly* f, int64_t p) {
  if (!f->size) return;
  const int64_t inverse = gf_power(f->coefficients[f->size - 1], (uint64_t)(p - 2), p);
  for (size_t i = 0; i < f->size; ++i) f->coefficients[i] = gf_mul(f->coefficients[i], inverse, p);
}

/* Replaces *out by the monic Euclidean gcd of normalized operands. */
static datamunge_status gf_gcd(const poly* a_in, const poly* b_in, int64_t p, poly* out) {
  datamunge_status st = DATAMUNGE_OK;
  poly a = {NULL, 0}, b = {NULL, 0}, r = {NULL, 0};
  if ((st = gf_copy(&a, a_in)) != DATAMUNGE_OK) goto end;
  if ((st = gf_copy(&b, b_in)) != DATAMUNGE_OK) goto end;
  while (b.size) {
    if ((st = gf_remainder(&a, &b, p, &r)) != DATAMUNGE_OK) goto end;
    gf_move(&a, &b);
    gf_move(&b, &r);
  }
  gf_monic(&a, p);
  gf_move(out, &a);
end:
  gf_release(&a);
  gf_release(&b);
  gf_release(&r);
  return st;
}

/* Replaces *out by the formal derivative of a normalized polynomial. */
static datamunge_status gf_derivative(const poly* f, int64_t p, poly* out) {
  poly r = {NULL, 0};
  if (f->size >= 2) {
    DATAMUNGE_TRY(gf_new(&r, f->size - 1));
    for (size_t i = 1; i < f->size; ++i)
      r.coefficients[i - 1] = gf_mul(f->coefficients[i], (int64_t)(i % (uint64_t)p), p);
    gf_trim(&r);
  }
  gf_move(out, &r);
  return DATAMUNGE_OK;
}

/* ---- Cantor-Zassenhaus context ---------------------------------------------------------------- */

typedef struct gf_cz_context {
  int64_t p;                                            /* validated prime */
  datamunge_algorithms_CantorZassenhausOptions options; /* seed and caps */
  datamunge_algorithms_CantorZassenhausWork work;       /* actual counters */
} gf_cz_context;

/* Budget-checked multiply-then-reduce. */
static datamunge_status gf_modular_product(gf_cz_context* c, const poly* a, const poly* b, const poly* m,
                                           poly* out) {
  if (c->options.max_modular_products && c->work.modular_products >= c->options.max_modular_products)
    return gf_length("Cantor-Zassenhaus: modular-product budget exceeded");
  DATAMUNGE_TRY(gf_count(&c->work.modular_products, 1));
  poly product = {NULL, 0};
  DATAMUNGE_TRY(gf_multiply(a, b, c->p, &product));
  const datamunge_status st = gf_remainder(&product, m, c->p, out);
  gf_release(&product);
  return st;
}

/* Binary polynomial power base^exponent mod m. */
static datamunge_status gf_poly_power(gf_cz_context* c, const poly* base_in, uint64_t exponent, const poly* m,
                                      poly* out) {
  DATAMUNGE_TRY(gf_count(&c->work.modular_power_calls, 1));
  datamunge_status st = DATAMUNGE_OK;
  poly base = {NULL, 0}, value = {NULL, 0};
  if ((st = gf_remainder(base_in, m, c->p, &base)) != DATAMUNGE_OK) goto end;
  if ((st = gf_remainder(&gf_one, m, c->p, &value)) != DATAMUNGE_OK) goto end;
  while (exponent) {
    if (exponent & 1)
      if ((st = gf_modular_product(c, &value, &base, m, &value)) != DATAMUNGE_OK) goto end;
    exponent >>= 1;
    if (exponent)
      if ((st = gf_modular_product(c, &base, &base, m, &base)) != DATAMUNGE_OK) goto end;
  }
  gf_move(out, &value);
end:
  gf_release(&base);
  gf_release(&value);
  return st;
}

/* Counted gcd request. */
static datamunge_status gf_common_divisor(gf_cz_context* c, const poly* a, const poly* b, poly* out) {
  DATAMUNGE_TRY(gf_count(&c->work.gcd_calls, 1));
  return gf_gcd(a, b, c->p, out);
}

/* Legacy xorshift64 stream (zero seed maps to 0x1234567). */
static uint64_t gf_xorshift_next(uint64_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 7;
  *state ^= *state << 17;
  return *state;
}

/* h^((p^d-1)/2) modulo m without materializing p^d. */
static datamunge_status gf_character(const poly* h, size_t d, const poly* m, gf_cz_context* c, poly* out) {
  const uint64_t half = (uint64_t)((c->p - 1) / 2);
  datamunge_status st = DATAMUNGE_OK;
  poly first = {NULL, 0}, value = {NULL, 0}, powered = {NULL, 0};
  if ((st = gf_poly_power(c, h, half, m, &first)) != DATAMUNGE_OK) goto end;
  if ((st = gf_copy(&value, &first)) != DATAMUNGE_OK) goto end;
  for (size_t i = 1; i < d; ++i) {
    if ((st = gf_poly_power(c, &value, (uint64_t)c->p, m, &powered)) != DATAMUNGE_OK) goto end;
    if ((st = gf_modular_product(c, &powered, &first, m, &value)) != DATAMUNGE_OK) goto end;
  }
  gf_move(out, &value);
end:
  gf_release(&first);
  gf_release(&value);
  gf_release(&powered);
  return st;
}

static void gf_trial_free(datamunge_algorithms_CZEqualDegreeTrial* t) {
  gf_release(&t->target);
  gf_release(&t->candidate);
  gf_release(&t->initial_gcd);
  gf_release(&t->character);
  gf_release(&t->split_gcd);
  gf_release(&t->quotient);
}

static void gf_ddf_step_free(datamunge_algorithms_CZDistinctDegreeStep* s) {
  gf_release(&s->remaining_before);
  gf_release(&s->frobenius);
  gf_release(&s->bucket);
  gf_release(&s->remaining_after);
}

/* Appends (moves) @p f to the factor list of @p out. */
static datamunge_status gf_push_factor(datamunge_algorithms_CantorZassenhausTrace* out, poly* f) {
  DATAMUNGE_TRY(gf_push_slot((void**)&out->factors, out->factor_count, sizeof(poly)));
  out->factors[out->factor_count].coefficients = NULL;
  out->factors[out->factor_count].size         = 0;
  gf_move(&out->factors[out->factor_count++], f);
  return DATAMUNGE_OK;
}

/* Appends (moves) @p f to a pending stack. */
static datamunge_status gf_push_pending(poly** stack, size_t* count, poly* f) {
  DATAMUNGE_TRY(gf_push_slot((void**)stack, *count, sizeof(poly)));
  (*stack)[*count].coefficients = NULL;
  (*stack)[*count].size         = 0;
  gf_move(&(*stack)[(*count)++], f);
  return DATAMUNGE_OK;
}

/* Splits a monic squarefree degree-d bucket by iterative depth-first random attempts. */
static datamunge_status gf_equal_degree(const poly* bucket, size_t d, uint64_t* rng, gf_cz_context* c, bool record,
                                        datamunge_algorithms_CantorZassenhausTrace* out) {
  datamunge_status st = DATAMUNGE_OK;
  poly* pending       = NULL;
  size_t pending_count = 0;
  poly target = {NULL, 0}, candidate = {NULL, 0}, g = {NULL, 0}, value = {NULL, 0}, diff = {NULL, 0},
       quotient = {NULL, 0};
  datamunge_algorithms_CZEqualDegreeTrial trial;
  memset(&trial, 0, sizeof(trial));
  if ((st = gf_copy(&target, bucket)) != DATAMUNGE_OK) goto end;
  if ((st = gf_push_pending(&pending, &pending_count, &target)) != DATAMUNGE_OK) goto end;
  while (pending_count) {
    target = pending[--pending_count];
    if (target.size - 1 == d) {
      if ((st = gf_push_factor(out, &target)) != DATAMUNGE_OK) goto end;
      continue;
    }
    bool accepted = false;
    while (!accepted) {
      if (c->options.max_random_trials && c->work.random_trials >= c->options.max_random_trials) {
        st = gf_length("Cantor-Zassenhaus: random-trial budget exceeded");
        goto end;
      }
      memset(&trial, 0, sizeof(trial));
      trial.attempt = c->work.random_trials;
      trial.degree  = d;
      if (record && (st = gf_copy(&trial.target, &target)) != DATAMUNGE_OK) goto end;
      if ((st = gf_count(&c->work.random_trials, 1)) != DATAMUNGE_OK) goto end;
      if ((st = gf_new(&candidate, target.size - 1)) != DATAMUNGE_OK) goto end;
      for (size_t i = 0; i < candidate.size; ++i) {
        if ((st = gf_count(&c->work.random_words, 1)) != DATAMUNGE_OK) goto end;
        candidate.coefficients[i] = (int64_t)(gf_xorshift_next(rng) % (uint64_t)c->p);
      }
      gf_trim(&candidate);
      if (record && (st = gf_copy(&trial.candidate, &candidate)) != DATAMUNGE_OK) goto end;
      if (candidate.size > 1) {
        if ((st = gf_common_divisor(c, &candidate, &target, &g)) != DATAMUNGE_OK) goto end;
        if (record && (st = gf_copy(&trial.initial_gcd, &g)) != DATAMUNGE_OK) goto end;
        if (g.size <= 1 || g.size == target.size) {
          if ((st = gf_character(&candidate, d, &target, c, &value)) != DATAMUNGE_OK) goto end;
          if (record) {
            trial.used_character = true;
            if ((st = gf_copy(&trial.character, &value)) != DATAMUNGE_OK) goto end;
          }
          if ((st = gf_sub(&value, &gf_one, c->p, &diff)) != DATAMUNGE_OK) goto end;
          if ((st = gf_common_divisor(c, &diff, &target, &g)) != DATAMUNGE_OK) goto end;
          gf_release(&value);
          gf_release(&diff);
        }
        if (record && (st = gf_copy(&trial.split_gcd, &g)) != DATAMUNGE_OK) goto end;
        if (g.size > 1 && g.size < target.size) {
          if ((st = gf_divide(&target, &g, c->p, NULL, NULL, &quotient, NULL)) != DATAMUNGE_OK) goto end;
          if (record) {
            trial.accepted = true;
            if ((st = gf_copy(&trial.quotient, &quotient)) != DATAMUNGE_OK) goto end;
          }
          if ((st = gf_push_pending(&pending, &pending_count, &quotient)) != DATAMUNGE_OK) goto end;
          if ((st = gf_push_pending(&pending, &pending_count, &g)) != DATAMUNGE_OK) goto end;
          accepted = true;
        }
        gf_release(&g);
      }
      gf_release(&candidate);
      if (record) {
        if ((st = gf_push_slot((void**)&out->equal_degree, out->equal_degree_count, sizeof(trial))) !=
            DATAMUNGE_OK)
          goto end;
        out->equal_degree[out->equal_degree_count++] = trial;
        memset(&trial, 0, sizeof(trial));
      }
    }
    gf_release(&target);
  }
end:
  gf_trial_free(&trial);
  gf_release(&target);
  gf_release(&candidate);
  gf_release(&g);
  gf_release(&value);
  gf_release(&diff);
  gf_release(&quotient);
  for (size_t i = 0; i < pending_count; ++i) gf_release(&pending[i]);
  datamunge_free(pending);
  return st;
}

/* Shared factorization kernel; @p record retains normalization and DDF/EDF records. */
static datamunge_status gf_factor(const int64_t* f, size_t n, int64_t p,
                                  const datamunge_algorithms_CantorZassenhausOptions* options, bool record,
                                  datamunge_algorithms_CantorZassenhausTrace* result) {
  DATAMUNGE_TRY(gf_field(p));
  if (p == 2) return gf_invalid("Cantor-Zassenhaus: odd prime required");
  datamunge_status st = DATAMUNGE_OK;
  datamunge_algorithms_CantorZassenhausTrace out;
  memset(&out, 0, sizeof(out));
  datamunge_algorithms_CZDistinctDegreeStep step;
  memset(&step, 0, sizeof(step));
  poly remaining = {NULL, 0}, derivative = {NULL, 0}, squarefree = {NULL, 0}, frobenius = {NULL, 0},
       diff = {NULL, 0}, bucket = {NULL, 0};
  if ((st = gf_reduce(f, n, p, &remaining)) != DATAMUNGE_OK) goto fail;
  if (!remaining.size) {
    st = gf_invalid("Cantor-Zassenhaus: zero polynomial");
    goto fail;
  }
  out.modulus             = p;
  out.options             = *options;
  out.leading_coefficient = remaining.coefficients[remaining.size - 1];
  if (record && (st = gf_copy(&out.input, &remaining)) != DATAMUNGE_OK) goto fail;
  gf_monic(&remaining, p);
  if (record && (st = gf_copy(&out.monic_input, &remaining)) != DATAMUNGE_OK) goto fail;
  gf_cz_context context;
  memset(&context, 0, sizeof(context));
  context.p       = p;
  context.options = *options;
  if ((st = gf_derivative(&remaining, p, &derivative)) != DATAMUNGE_OK) goto fail;
  if ((st = gf_common_divisor(&context, &remaining, &derivative, &squarefree)) != DATAMUNGE_OK) goto fail;
  if (!gf_is_one(&squarefree)) {
    st = gf_invalid("Cantor-Zassenhaus: squarefree polynomial required");
    goto fail;
  }
  if (record) gf_move(&out.squarefree_gcd, &squarefree);
  uint64_t rng = options->seed ? options->seed : 0x1234567ULL;
  if ((st = gf_remainder(&gf_x, &remaining, p, &frobenius)) != DATAMUNGE_OK) goto fail;
  for (size_t d = 1; remaining.size > 1 && d <= (remaining.size - 1) / 2; ++d) {
    if ((st = gf_count(&context.work.distinct_degree_steps, 1)) != DATAMUNGE_OK) goto fail;
    memset(&step, 0, sizeof(step));
    step.degree = d;
    if (record && (st = gf_copy(&step.remaining_before, &remaining)) != DATAMUNGE_OK) goto fail;
    if ((st = gf_poly_power(&context, &frobenius, (uint64_t)p, &remaining, &frobenius)) != DATAMUNGE_OK) goto fail;
    if ((st = gf_sub(&frobenius, &gf_x, p, &diff)) != DATAMUNGE_OK) goto fail;
    if ((st = gf_common_divisor(&context, &diff, &remaining, &bucket)) != DATAMUNGE_OK) goto fail;
    if (record) {
      if ((st = gf_copy(&step.frobenius, &frobenius)) != DATAMUNGE_OK) goto fail;
      if ((st = gf_copy(&step.bucket, &bucket)) != DATAMUNGE_OK) goto fail;
    }
    if (bucket.size > 1) {
      if ((st = gf_equal_degree(&bucket, d, &rng, &context, record, &out)) != DATAMUNGE_OK) goto fail;
      if ((st = gf_divide(&remaining, &bucket, p, NULL, NULL, &remaining, NULL)) != DATAMUNGE_OK) goto fail;
      if ((st = gf_remainder(&frobenius, &remaining, p, &frobenius)) != DATAMUNGE_OK) goto fail;
    }
    if (record) {
      if ((st = gf_copy(&step.remaining_after, &remaining)) != DATAMUNGE_OK) goto fail;
      if ((st = gf_push_slot((void**)&out.distinct_degree, out.distinct_degree_count, sizeof(step))) !=
          DATAMUNGE_OK)
        goto fail;
      out.distinct_degree[out.distinct_degree_count++] = step;
      memset(&step, 0, sizeof(step));
    }
    gf_release(&diff);
    gf_release(&bucket);
  }
  if (record && (st = gf_copy(&out.residual, &remaining)) != DATAMUNGE_OK) goto fail;
  if (remaining.size > 1 && (st = gf_push_factor(&out, &remaining)) != DATAMUNGE_OK) goto fail;
  out.work = context.work;
  *result  = out;
  memset(&out, 0, sizeof(out));
fail:
  datamunge_algorithms_CantorZassenhausTrace_free(&out);
  gf_ddf_step_free(&step);
  gf_release(&remaining);
  gf_release(&derivative);
  gf_release(&squarefree);
  gf_release(&frobenius);
  gf_release(&diff);
  gf_release(&bucket);
  return st;
}

/* ---- Chien search ----------------------------------------------------------------------------- */

typedef struct gf_chien_context {
  int64_t p;                                /* validated prime */
  datamunge_algorithms_ChienOptions options; /* caps */
  datamunge_algorithms_ChienWork work;       /* actual counters */
} gf_chien_context;

/* Admits one trial divisor or generator power test. */
static datamunge_status gf_generator_step(gf_chien_context* c) {
  if (c->options.max_generator_steps && c->work.generator_steps == c->options.max_generator_steps)
    return gf_length("Chien search: generator step budget exhausted");
  return gf_count(&c->work.generator_steps, 1);
}

/* Smallest primitive root, recording factors and power tests into @p trace when non-NULL. */
static datamunge_status gf_primitive_root(gf_chien_context* c, datamunge_algorithms_ChienTrace* trace,
                                          int64_t* generator) {
  const int64_t p = c->p;
  if (p == 2) {
    *generator = 1;
    return DATAMUNGE_OK;
  }
  int64_t n = p - 1;
  int64_t primes[64]; /* distinct prime factors of a positive int64: at most 15 */
  size_t prime_count = 0;
  for (int64_t f = 2; f <= n / f; ++f) {
    DATAMUNGE_TRY(gf_generator_step(c));
    DATAMUNGE_TRY(gf_count(&c->work.generator_divisors, 1));
    if (n % f == 0) {
      primes[prime_count++] = f;
      while (n % f == 0) n /= f;
    }
  }
  if (n > 1) primes[prime_count++] = n;
  if (trace) {
    trace->generator_factors = (int64_t*)datamunge_alloc(prime_count * sizeof(int64_t));
    if (!trace->generator_factors) return gf_no_memory();
    memcpy(trace->generator_factors, primes, prime_count * sizeof(int64_t));
    trace->generator_factor_count = prime_count;
  }
  for (int64_t g = 2; g < p; ++g) {
    bool valid = true;
    for (size_t k = 0; k < prime_count; ++k) {
      const int64_t q = primes[k];
      DATAMUNGE_TRY(gf_generator_step(c));
      DATAMUNGE_TRY(gf_count(&c->work.generator_tests, 1));
      int64_t value;
      DATAMUNGE_TRY(gf_power_counted(g, (uint64_t)((p - 1) / q), p, &c->work.generator_products, &value));
      if (trace) {
        DATAMUNGE_TRY(gf_push_slot((void**)&trace->generator_tests, trace->generator_test_count,
                                   sizeof(datamunge_algorithms_ChienGeneratorTest)));
        datamunge_algorithms_ChienGeneratorTest* t = &trace->generator_tests[trace->generator_test_count++];
        t->candidate                               = g;
        t->q                                       = q;
        t->value                                   = value;
      }
      if (value == 1) {
        valid = false;
        break;
      }
    }
    if (valid) {
      *generator = g;
      return DATAMUNGE_OK;
    }
  }
  *generator = 1; /* a valid prime field always has a primitive root */
  return DATAMUNGE_OK;
}

/* Appends a root. */
static datamunge_status gf_push_root(datamunge_algorithms_ChienTrace* t, int64_t root) {
  DATAMUNGE_TRY(gf_push_slot((void**)&t->roots, t->root_count, sizeof(int64_t)));
  t->roots[t->root_count++] = root;
  return DATAMUNGE_OK;
}

/* Shared Chien kernel: shortcuts, primitive-root recurrence and optional provenance. */
static datamunge_status gf_chien(const int64_t* f, size_t n, int64_t p, const datamunge_algorithms_ChienOptions* options,
                                 bool record, datamunge_algorithms_ChienTrace* result) {
  DATAMUNGE_TRY(gf_field(p));
  datamunge_status st = DATAMUNGE_OK;
  datamunge_algorithms_ChienTrace out;
  memset(&out, 0, sizeof(out));
  poly normalized = {NULL, 0}, terms = {NULL, 0}, powers = {NULL, 0};
  if ((st = gf_reduce(f, n, p, &normalized)) != DATAMUNGE_OK) goto fail;
  out.modulus = p;
  out.path    = DATAMUNGE_ALGORITHMS_CHIEN_ZERO;
  if (record && (st = gf_copy(&out.input, &normalized)) != DATAMUNGE_OK) goto fail;
  gf_chien_context context;
  memset(&context, 0, sizeof(context));
  context.p       = p;
  context.options = *options;
  if (!normalized.size) goto done;
  if (normalized.size == 1) {
    out.path = DATAMUNGE_ALGORITHMS_CHIEN_CONSTANT;
    goto done;
  }
  if (normalized.size == 2) {
    out.path = DATAMUNGE_ALGORITHMS_CHIEN_LINEAR;
    int64_t inverse;
    if ((st = gf_power_counted(normalized.coefficients[1], (uint64_t)(p - 2), p, &context.work.linear_products,
                               &inverse)) != DATAMUNGE_OK)
      goto fail;
    if ((st = gf_push_root(&out, gf_mul(gf_mod(-normalized.coefficients[0], p), inverse, p))) != DATAMUNGE_OK)
      goto fail;
    if ((st = gf_count(&context.work.linear_products, 1)) != DATAMUNGE_OK) goto fail;
    out.work = context.work;
    goto done;
  }
  out.path               = DATAMUNGE_ALGORITHMS_CHIEN_INCREMENTAL;
  const uint64_t points = (uint64_t)p;
  if ((options->max_points && points > options->max_points) || points > SIZE_MAX) {
    st = gf_length("Chien search: complete field-point budget exceeded");
    goto fail;
  }
  const size_t nonzero = (size_t)(points - 1), terms_count = normalized.size;
  if (terms_count > SIZE_MAX / nonzero ||
      (options->max_term_products && terms_count > options->max_term_products / nonzero)) {
    st = gf_length("Chien search: complete term-product budget exceeded");
    goto fail;
  }
  if (record && nonzero > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_ChienStep)) {
    st = gf_length("Chien search: record capacity exceeded");
    goto fail;
  }
  out.zero_checked = true;
  out.zero_value   = normalized.coefficients[0];
  if ((st = gf_count(&context.work.field_points, 1)) != DATAMUNGE_OK) goto fail;
  if (!normalized.coefficients[0] && (st = gf_push_root(&out, 0)) != DATAMUNGE_OK) goto fail;
  if ((st = gf_primitive_root(&context, record ? &out : NULL, &out.generator)) != DATAMUNGE_OK) goto fail;
  if (record) {
    out.steps = (datamunge_algorithms_ChienStep*)datamunge_calloc(nonzero, sizeof(datamunge_algorithms_ChienStep));
    if (!out.steps) {
      st = gf_no_memory();
      goto fail;
    }
  }
  if ((st = gf_copy(&terms, &normalized)) != DATAMUNGE_OK) goto fail;
  if ((st = gf_new(&powers, terms_count)) != DATAMUNGE_OK) goto fail;
  for (size_t j = 0; j < terms_count; ++j)
    if ((st = gf_power_counted(out.generator, (uint64_t)j, p, &context.work.setup_products,
                               &powers.coefficients[j])) != DATAMUNGE_OK)
      goto fail;
  if (record && (st = gf_copy(&out.multipliers, &powers)) != DATAMUNGE_OK) goto fail;
  int64_t point = 1;
  for (size_t i = 0; i < nonzero; ++i) {
    int64_t sum = 0;
    for (size_t j = 0; j < terms_count; ++j) {
      sum = gf_add(sum, terms.coefficients[j], p);
      if ((st = gf_count(&context.work.sum_additions, 1)) != DATAMUNGE_OK) goto fail;
    }
    if ((st = gf_count(&context.work.field_points, 1)) != DATAMUNGE_OK) goto fail;
    if (!sum && (st = gf_push_root(&out, point)) != DATAMUNGE_OK) goto fail;
    if (record) {
      datamunge_algorithms_ChienStep* s = &out.steps[out.step_count];
      if ((st = gf_copy(&s->terms, &terms)) != DATAMUNGE_OK) goto fail;
      s->exponent = i;
      s->point    = point;
      s->value    = sum;
      s->root     = sum == 0;
      ++out.step_count;
    }
    for (size_t j = 0; j < terms_count; ++j) {
      terms.coefficients[j] = gf_mul(terms.coefficients[j], powers.coefficients[j], p);
      if ((st = gf_count(&context.work.term_products, 1)) != DATAMUNGE_OK) goto fail;
    }
    point = gf_mul(point, out.generator, p);
    if ((st = gf_count(&context.work.point_products, 1)) != DATAMUNGE_OK) goto fail;
  }
  if (record) {
    gf_move(&out.final_terms, &terms);
    out.final_point = point;
  }
  out.work = context.work;
done:
  *result = out;
  memset(&out, 0, sizeof(out));
fail:
  datamunge_algorithms_ChienTrace_free(&out);
  gf_release(&normalized);
  gf_release(&terms);
  gf_release(&powers);
  return st;
}

/* ---- public API ------------------------------------------------------------------------------- */

datamunge_algorithms_PolynomialDivisionOptions datamunge_algorithms_polynomial_division_default_options(void) {
  const datamunge_algorithms_PolynomialDivisionOptions o = {1000000, 1000000};
  return o;
}

datamunge_algorithms_CantorZassenhausOptions datamunge_algorithms_cantor_zassenhaus_default_options(void) {
  const datamunge_algorithms_CantorZassenhausOptions o = {0x9E3779B97F4A7C15ULL, 0, 0};
  return o;
}

datamunge_status datamunge_algorithms_poly_normalize_gf(const int64_t* f, size_t n, int64_t p,
                                                        datamunge_algorithms_GFPoly* out) {
  DATAMUNGE_TRY(gf_field(p));
  poly r = {NULL, 0};
  DATAMUNGE_TRY(gf_reduce(f, n, p, &r));
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_poly_multiply_gf(const int64_t* a, size_t a_size, const int64_t* b,
                                                       size_t b_size, int64_t p, datamunge_algorithms_GFPoly* out) {
  DATAMUNGE_TRY(gf_field(p));
  datamunge_status st = DATAMUNGE_OK;
  poly x = {NULL, 0}, y = {NULL, 0}, r = {NULL, 0};
  if ((st = gf_reduce(a, a_size, p, &x)) != DATAMUNGE_OK) goto end;
  if ((st = gf_reduce(b, b_size, p, &y)) != DATAMUNGE_OK) goto end;
  if ((st = gf_multiply(&x, &y, p, &r)) != DATAMUNGE_OK) goto end;
  *out = r;
end:
  gf_release(&x);
  gf_release(&y);
  return st;
}

datamunge_status datamunge_algorithms_poly_divmod_gf(const int64_t* a, size_t a_size, const int64_t* b,
                                                     size_t b_size, int64_t p, datamunge_algorithms_PolyDivMod* out) {
  DATAMUNGE_TRY(gf_field(p));
  datamunge_status st = DATAMUNGE_OK;
  poly x = {NULL, 0}, y = {NULL, 0}, q = {NULL, 0}, r = {NULL, 0};
  if ((st = gf_reduce(b, b_size, p, &y)) != DATAMUNGE_OK) goto end;
  if (!y.size) {
    st = gf_invalid("GF polynomial: zero divisor");
    goto end;
  }
  if ((st = gf_reduce(a, a_size, p, &x)) != DATAMUNGE_OK) goto end;
  if ((st = gf_divide(&x, &y, p, NULL, NULL, &q, &r)) != DATAMUNGE_OK) goto end;
  out->quotient  = q;
  out->remainder = r;
end:
  gf_release(&x);
  gf_release(&y);
  return st;
}

datamunge_status datamunge_algorithms_poly_divmod_gf_trace(
    const int64_t* a, size_t a_size, const int64_t* b, size_t b_size, int64_t p,
    const datamunge_algorithms_PolynomialDivisionOptions* options, datamunge_algorithms_PolynomialDivisionTrace* out) {
  DATAMUNGE_TRY(gf_field(p));
  const datamunge_algorithms_PolynomialDivisionOptions o =
      options ? *options : datamunge_algorithms_polynomial_division_default_options();
  datamunge_status st = DATAMUNGE_OK;
  datamunge_algorithms_PolynomialDivisionTrace trace;
  memset(&trace, 0, sizeof(trace));
  poly x = {NULL, 0}, y = {NULL, 0};
  if ((st = gf_reduce(b, b_size, p, &y)) != DATAMUNGE_OK) goto end;
  if (!y.size) {
    st = gf_invalid("GF polynomial: zero divisor");
    goto end;
  }
  if ((st = gf_reduce(a, a_size, p, &x)) != DATAMUNGE_OK) goto end;
  if ((st = gf_divide(&x, &y, p, &trace, &o, &trace.result.quotient, &trace.result.remainder)) != DATAMUNGE_OK)
    goto end;
  *out = trace;
  memset(&trace, 0, sizeof(trace));
end:
  datamunge_algorithms_PolynomialDivisionTrace_free(&trace);
  gf_release(&x);
  gf_release(&y);
  return st;
}

datamunge_status datamunge_algorithms_poly_gcd_gf(const int64_t* a, size_t a_size, const int64_t* b, size_t b_size,
                                                  int64_t p, datamunge_algorithms_GFPoly* out) {
  DATAMUNGE_TRY(gf_field(p));
  datamunge_status st = DATAMUNGE_OK;
  poly x = {NULL, 0}, y = {NULL, 0}, r = {NULL, 0};
  if ((st = gf_reduce(a, a_size, p, &x)) != DATAMUNGE_OK) goto end;
  if ((st = gf_reduce(b, b_size, p, &y)) != DATAMUNGE_OK) goto end;
  if ((st = gf_gcd(&x, &y, p, &r)) != DATAMUNGE_OK) goto end;
  *out = r;
end:
  gf_release(&x);
  gf_release(&y);
  return st;
}

datamunge_status datamunge_algorithms_poly_evaluate_gf(const int64_t* f, size_t n, int64_t x, int64_t p,
                                                       int64_t* out) {
  DATAMUNGE_TRY(gf_field(p));
  x             = gf_mod(x, p);
  int64_t value = 0;
  for (size_t i = n; i-- > 0;) value = gf_add(gf_mul(value, x, p), gf_mod(f[i], p), p);
  *out = value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_poly_derivative_gf(const int64_t* f, size_t n, int64_t p,
                                                         datamunge_algorithms_GFPoly* out) {
  DATAMUNGE_TRY(gf_field(p));
  poly x = {NULL, 0}, r = {NULL, 0};
  DATAMUNGE_TRY(gf_reduce(f, n, p, &x));
  const datamunge_status st = gf_derivative(&x, p, &r);
  gf_release(&x);
  if (st == DATAMUNGE_OK) *out = r;
  return st;
}

datamunge_status datamunge_algorithms_poly_is_squarefree_gf(const int64_t* f, size_t n, int64_t p, bool* out) {
  DATAMUNGE_TRY(gf_field(p));
  datamunge_status st = DATAMUNGE_OK;
  poly x = {NULL, 0}, d = {NULL, 0}, g = {NULL, 0};
  if ((st = gf_reduce(f, n, p, &x)) != DATAMUNGE_OK) goto end;
  if (!x.size) {
    *out = false;
    goto end;
  }
  if ((st = gf_derivative(&x, p, &d)) != DATAMUNGE_OK) goto end;
  if ((st = gf_gcd(&x, &d, p, &g)) != DATAMUNGE_OK) goto end;
  *out = gf_is_one(&g);
end:
  gf_release(&x);
  gf_release(&d);
  gf_release(&g);
  return st;
}

datamunge_status datamunge_algorithms_poly_is_irreducible_gf(const int64_t* f, size_t n, int64_t p, bool* out) {
  DATAMUNGE_TRY(gf_field(p));
  datamunge_status st = DATAMUNGE_OK;
  poly normalized = {NULL, 0}, h = {NULL, 0}, diff = {NULL, 0}, g = {NULL, 0};
  if ((st = gf_reduce(f, n, p, &normalized)) != DATAMUNGE_OK) goto end;
  gf_monic(&normalized, p);
  if (normalized.size < 2) {
    *out = false;
    goto end;
  }
  gf_cz_context context;
  memset(&context, 0, sizeof(context));
  context.p       = p;
  context.options = datamunge_algorithms_cantor_zassenhaus_default_options();
  if ((st = gf_remainder(&gf_x, &normalized, p, &h)) != DATAMUNGE_OK) goto end;
  bool irreducible = true;
  for (size_t d = 1; d <= (normalized.size - 1) / 2; ++d) {
    if ((st = gf_poly_power(&context, &h, (uint64_t)p, &normalized, &h)) != DATAMUNGE_OK) goto end;
    if ((st = gf_sub(&h, &gf_x, p, &diff)) != DATAMUNGE_OK) goto end;
    if ((st = gf_gcd(&diff, &normalized, p, &g)) != DATAMUNGE_OK) goto end;
    if (g.size > 1) {
      irreducible = false;
      break;
    }
  }
  *out = irreducible;
end:
  gf_release(&normalized);
  gf_release(&h);
  gf_release(&diff);
  gf_release(&g);
  return st;
}

/* Growable NUL-terminated text. */
typedef struct gf_text {
  char* data;
  size_t size, capacity;
} gf_text;

static datamunge_status gf_text_append(gf_text* t, const char* s) {
  const size_t n = strlen(s);
  if (t->size + n + 1 > t->capacity) {
    size_t capacity = t->capacity ? t->capacity : 32;
    while (capacity < t->size + n + 1) capacity *= 2;
    char* grown = (char*)datamunge_realloc(t->data, capacity);
    if (!grown) return gf_no_memory();
    t->data     = grown;
    t->capacity = capacity;
  }
  memcpy(t->data + t->size, s, n + 1);
  t->size += n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_poly_string_gf(const int64_t* f, size_t n, int64_t p, char** out,
                                                     size_t* out_size) {
  DATAMUNGE_TRY(gf_field(p));
  datamunge_status st = DATAMUNGE_OK;
  poly x              = {NULL, 0};
  gf_text text        = {NULL, 0, 0};
  char number[32];
  if ((st = gf_reduce(f, n, p, &x)) != DATAMUNGE_OK) goto end;
  for (size_t i = x.size; i-- > 0;)
    if (x.coefficients[i]) {
      if (text.size && (st = gf_text_append(&text, " + ")) != DATAMUNGE_OK) goto end;
      if (!i || x.coefficients[i] != 1) {
        snprintf(number, sizeof(number), "%" PRId64, x.coefficients[i]);
        if ((st = gf_text_append(&text, number)) != DATAMUNGE_OK) goto end;
      }
      if (i) {
        if ((st = gf_text_append(&text, "x")) != DATAMUNGE_OK) goto end;
        if (i > 1) {
          snprintf(number, sizeof(number), "^%zu", i);
          if ((st = gf_text_append(&text, number)) != DATAMUNGE_OK) goto end;
        }
      }
    }
  if (!text.size && (st = gf_text_append(&text, "0")) != DATAMUNGE_OK) goto end;
  *out = text.data;
  if (out_size) *out_size = text.size;
  text.data = NULL;
end:
  datamunge_free(text.data);
  gf_release(&x);
  return st;
}

datamunge_status datamunge_algorithms_chien_search_with_options(const int64_t* f, size_t n, int64_t p,
                                                                const datamunge_algorithms_ChienOptions* options,
                                                                int64_t** roots, size_t* root_count) {
  const datamunge_algorithms_ChienOptions none = {0, 0, 0};
  datamunge_algorithms_ChienTrace t;
  DATAMUNGE_TRY(gf_chien(f, n, p, options ? options : &none, false, &t));
  *roots      = t.roots;
  *root_count = t.root_count;
  t.roots     = NULL;
  t.root_count = 0;
  datamunge_algorithms_ChienTrace_free(&t);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_chien_search(const int64_t* f, size_t n, int64_t p, int64_t** roots,
                                                   size_t* root_count) {
  return datamunge_algorithms_chien_search_with_options(f, n, p, NULL, roots, root_count);
}

datamunge_status datamunge_algorithms_chien_search_trace(const int64_t* f, size_t n, int64_t p,
                                                         const datamunge_algorithms_ChienOptions* options,
                                                         datamunge_algorithms_ChienTrace* out) {
  const datamunge_algorithms_ChienOptions none = {0, 0, 0};
  return gf_chien(f, n, p, options ? options : &none, true, out);
}

datamunge_status datamunge_algorithms_cantor_zassenhaus_with_options(
    const int64_t* f, size_t n, int64_t p, const datamunge_algorithms_CantorZassenhausOptions* options,
    datamunge_algorithms_GFPoly** factors, size_t* factor_count) {
  const datamunge_algorithms_CantorZassenhausOptions o =
      options ? *options : datamunge_algorithms_cantor_zassenhaus_default_options();
  datamunge_algorithms_CantorZassenhausTrace t;
  DATAMUNGE_TRY(gf_factor(f, n, p, &o, false, &t));
  *factors      = t.factors;
  *factor_count = t.factor_count;
  t.factors     = NULL;
  t.factor_count = 0;
  datamunge_algorithms_CantorZassenhausTrace_free(&t);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cantor_zassenhaus(const int64_t* f, size_t n, int64_t p, uint64_t seed,
                                                        datamunge_algorithms_GFPoly** factors, size_t* factor_count) {
  datamunge_algorithms_CantorZassenhausOptions o = datamunge_algorithms_cantor_zassenhaus_default_options();
  o.seed                                         = seed;
  return datamunge_algorithms_cantor_zassenhaus_with_options(f, n, p, &o, factors, factor_count);
}

datamunge_status datamunge_algorithms_cantor_zassenhaus_trace(
    const int64_t* f, size_t n, int64_t p, const datamunge_algorithms_CantorZassenhausOptions* options,
    datamunge_algorithms_CantorZassenhausTrace* out) {
  const datamunge_algorithms_CantorZassenhausOptions o =
      options ? *options : datamunge_algorithms_cantor_zassenhaus_default_options();
  return gf_factor(f, n, p, &o, true, out);
}

/* ---- release ---------------------------------------------------------------------------------- */

void datamunge_algorithms_GFPoly_free(datamunge_algorithms_GFPoly* f) {
  if (f) gf_release(f);
}

void datamunge_algorithms_GFPoly_array_free(datamunge_algorithms_GFPoly* polys, size_t count) {
  if (!polys) return;
  for (size_t i = 0; i < count; ++i) gf_release(&polys[i]);
  datamunge_free(polys);
}

void datamunge_algorithms_PolyDivMod_free(datamunge_algorithms_PolyDivMod* qr) {
  if (!qr) return;
  gf_release(&qr->quotient);
  gf_release(&qr->remainder);
}

void datamunge_algorithms_PolynomialDivisionTrace_free(datamunge_algorithms_PolynomialDivisionTrace* t) {
  if (!t) return;
  datamunge_algorithms_PolyDivMod_free(&t->result);
  gf_release(&t->dividend);
  gf_release(&t->divisor);
  for (size_t i = 0; i < t->step_count; ++i) gf_division_step_free(&t->steps[i]);
  datamunge_free(t->steps);
  memset(t, 0, sizeof(*t));
}

void datamunge_algorithms_ChienTrace_free(datamunge_algorithms_ChienTrace* t) {
  if (!t) return;
  gf_release(&t->input);
  datamunge_free(t->generator_factors);
  datamunge_free(t->generator_tests);
  gf_release(&t->multipliers);
  for (size_t i = 0; i < t->step_count; ++i) gf_release(&t->steps[i].terms);
  datamunge_free(t->steps);
  gf_release(&t->final_terms);
  datamunge_free(t->roots);
  memset(t, 0, sizeof(*t));
}

void datamunge_algorithms_CantorZassenhausTrace_free(datamunge_algorithms_CantorZassenhausTrace* t) {
  if (!t) return;
  gf_release(&t->input);
  gf_release(&t->monic_input);
  gf_release(&t->squarefree_gcd);
  gf_release(&t->residual);
  datamunge_algorithms_GFPoly_array_free(t->factors, t->factor_count);
  for (size_t i = 0; i < t->distinct_degree_count; ++i) gf_ddf_step_free(&t->distinct_degree[i]);
  datamunge_free(t->distinct_degree);
  for (size_t i = 0; i < t->equal_degree_count; ++i) gf_trial_free(&t->equal_degree[i]);
  datamunge_free(t->equal_degree);
  memset(t, 0, sizeof(*t));
}
