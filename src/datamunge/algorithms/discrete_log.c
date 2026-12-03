/** @file discrete_log.c
 *  @brief Shared exact fixed-width logarithm producers with step/digit observation.
 */
#include <datamunge/algorithms/discrete_log.h>
#include <datamunge/algorithms/extended_euclidean.h>
#include <datamunge/algorithms/miller_rabin.h>
#include <datamunge/algorithms/modular_exponentiation.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include "../base/platform/int128.h"

#include <limits.h>
#include <stdint.h>
#include <string.h>

/** @brief Growable record array. */
typedef struct Vec {
  void* data;  /**< Items. */
  size_t size; /**< Count. */
  size_t cap;  /**< Capacity. */
} Vec;

/** @brief Appends @p item (of @p elem bytes). */
static datamunge_status vec_push(Vec* v, const void* item, size_t elem) {
  if (v->size == v->cap) {
    const size_t next = v->cap ? v->cap * 2 : 16;
    void* grown = datamunge_realloc(v->data, next * elem);
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "discrete-log: out of memory");
    v->data = grown;
    v->cap = next;
  }
  memcpy((char*)v->data + v->size * elem, item, elem);
  ++v->size;
  return DATAMUNGE_OK;
}

/** @brief One run's selected-call and record admission. */
typedef struct Context {
  datamunge_algorithms_DiscreteLogOptions options; /**< Policies. */
  datamunge_algorithms_DiscreteLogWork* work;      /**< Work counts of this run. */
  size_t records;                                  /**< Records admitted. */
} Context;

/** @brief Admits a selected primitive call/check before executing it. */
static datamunge_status action(Context* ctx, size_t* counter) {
  if (ctx->work->operations == SIZE_MAX ||
      (ctx->options.max_operations && ctx->work->operations >= ctx->options.max_operations))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "discrete-log selected operation policy");
  ++ctx->work->operations;
  ++*counter;
  return DATAMUNGE_OK;
}

/** @brief Admits one record before copying it. */
static datamunge_status record(Context* ctx) {
  if (ctx->records == SIZE_MAX || (ctx->options.max_trace_records && ctx->records >= ctx->options.max_trace_records))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "discrete-log history policy");
  ++ctx->records;
  return DATAMUNGE_OK;
}

/** @brief Counted mod_pow. */
static datamunge_status power(Context* ctx, uint64_t a, uint64_t b, uint64_t m, uint64_t* out) {
  DATAMUNGE_TRY(action(ctx, &ctx->work->power_calls));
  return datamunge_algorithms_mod_pow(a, b, m, out);
}

/** @brief Counted mul_mod. */
static datamunge_status product(Context* ctx, uint64_t a, uint64_t b, uint64_t m, uint64_t* out) {
  DATAMUNGE_TRY(action(ctx, &ctx->work->modular_products));
  return datamunge_algorithms_mul_mod(a, b, m, out);
}

/** @brief Counted signed modular inverse. */
static datamunge_status inverse(Context* ctx, uint64_t a, uint64_t m, uint64_t* out) {
  DATAMUNGE_TRY(action(ctx, &ctx->work->inverse_calls));
  int64_t value;
  DATAMUNGE_TRY(datamunge_algorithms_modular_inverse((int64_t)a, (int64_t)m, &value));
  if (value < 0) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "discrete-log inverse unexpectedly absent");
  *out = (uint64_t)value;
  return DATAMUNGE_OK;
}

/** @brief Validates field, order and membership; reduces g and h. */
static datamunge_status validate(uint64_t* g, uint64_t* h, uint64_t p, uint64_t order, Context* ctx) {
  if (p < 2 || order == 0 || order > (uint64_t)LLONG_MAX || (p - 1) % order != 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "discrete-log modulus/order range");
  DATAMUNGE_TRY(action(ctx, &ctx->work->primality_calls));
  if (!datamunge_algorithms_is_probable_prime(p))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "discrete-log prime modulus required");
  *g %= p;
  *h %= p;
  if (*g == 0 || *h == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "discrete-log subgroup membership");
  uint64_t v;
  DATAMUNGE_TRY(power(ctx, *g, order, p, &v));
  if (v != 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "discrete-log subgroup membership");
  DATAMUNGE_TRY(power(ctx, *h, order, p, &v));
  if (v != 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "discrete-log subgroup membership");
  return DATAMUNGE_OK;
}

/** @brief Reduced unsigned subtraction. */
static uint64_t submod(uint64_t a, uint64_t b, uint64_t m) { return a >= b ? a - b : m - (b - a); }

/** @brief std::gcd for unsigned operands. */
static uint64_t gcd_u64(uint64_t a, uint64_t b) {
  while (b) {
    const uint64_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

/** @brief One three-way group update, optionally recorded. */
static datamunge_status step(datamunge_algorithms_RhoLogState* s, uint64_t g, uint64_t h, uint64_t p, uint64_t order,
                             Context* ctx, Vec* history, size_t attempt, size_t iteration, bool hare) {
  if (history) DATAMUNGE_TRY(record(ctx));
  const datamunge_algorithms_RhoLogState before = *s;
  const unsigned branch = (unsigned)(s->value % 3);
  switch (branch) {
    case 0:
      DATAMUNGE_TRY(product(ctx, s->value, h, p, &s->value));
      s->b = (s->b + 1) % order;
      break;
    case 1:
      DATAMUNGE_TRY(product(ctx, s->value, s->value, p, &s->value));
      s->a = (2 * s->a) % order;
      s->b = (2 * s->b) % order;
      break;
    default:
      DATAMUNGE_TRY(product(ctx, s->value, g, p, &s->value));
      s->a = (s->a + 1) % order;
      break;
  }
  ++ctx->work->walk_updates;
  if (history) {
    datamunge_algorithms_RhoLogStep rec;
    memset(&rec, 0, sizeof rec);
    rec.attempt = attempt;
    rec.iteration = iteration;
    rec.hare = hare;
    rec.branch = branch;
    rec.before = before;
    rec.after = *s;
    DATAMUNGE_TRY(vec_push(history, &rec, sizeof rec));
  }
  return DATAMUNGE_OK;
}

/** @brief Initial state g^a h^b from explicit exponents. */
static datamunge_status initial(uint64_t g, uint64_t h, uint64_t p, uint64_t order, uint64_t a, uint64_t b,
                                Context* ctx, datamunge_algorithms_RhoLogState* out) {
  a %= order;
  b %= order;
  uint64_t ga, hb;
  DATAMUNGE_TRY(power(ctx, g, a, p, &ga));
  DATAMUNGE_TRY(power(ctx, h, b, p, &hb));
  DATAMUNGE_TRY(product(ctx, ga, hb, p, &out->value));
  out->a = a;
  out->b = b;
  return DATAMUNGE_OK;
}

/** @brief The default (unsolved) run. */
static void init_run(datamunge_algorithms_DiscreteLogRun* r) {
  memset(r, 0, sizeof *r);
  r->exponent = -1;
  r->found = false;
}

/** @brief Restarted rho; records into @p steps / @p collisions when non-NULL. */
static datamunge_status rho(uint64_t g, uint64_t h, uint64_t p, uint64_t order,
                            datamunge_algorithms_DiscreteLogOptions options, datamunge_algorithms_DiscreteLogRun* r,
                            Vec* steps, Vec* collisions) {
  init_run(r);
  Context ctx = {options, &r->work, 0};
  DATAMUNGE_TRY(validate(&g, &h, p, order, &ctx));
  if (h == 1) {
    r->exponent = 0;
    r->found = true;
    return DATAMUNGE_OK;
  }
  datamunge_random_MersenneTwister64 rng;
  datamunge_random_MersenneTwister64_seed(&rng, 0x9e3779b97f4a7c15ULL ^ (g * 1000003ULL + h));
  const uint64_t limit = order > (UINT64_MAX - 64) / 8 ? UINT64_MAX : 8 * order + 64;
  for (size_t attempt = 0; attempt < options.max_attempts; ++attempt) {
    ++r->work.attempts;
    const uint64_t a = datamunge_random_MersenneTwister64_next(&rng) % order;
    const uint64_t b = datamunge_random_MersenneTwister64_next(&rng) % order;
    datamunge_algorithms_RhoLogState slow, fast;
    DATAMUNGE_TRY(initial(g, h, p, order, a, b, &ctx, &slow));
    fast = slow;
    for (uint64_t i = 0; i < limit; ++i) {
      DATAMUNGE_TRY(step(&slow, g, h, p, order, &ctx, steps, attempt, (size_t)(i + 1), false));
      DATAMUNGE_TRY(step(&fast, g, h, p, order, &ctx, steps, attempt, (size_t)(i + 1), true));
      DATAMUNGE_TRY(step(&fast, g, h, p, order, &ctx, steps, attempt, (size_t)(i + 1), true));
      if (slow.value != fast.value) continue;
      ++r->work.collisions;
      datamunge_algorithms_RhoLogCollision c;
      memset(&c, 0, sizeof c);
      c.attempt = attempt;
      c.iteration = (size_t)(i + 1);
      c.tortoise = slow;
      c.hare = fast;
      c.numerator = submod(slow.a, fast.a, order);
      c.denominator = submod(fast.b, slow.b, order);
      if (c.denominator) {
        c.gcd = gcd_u64(c.denominator, order);
        c.compatible = c.numerator % c.gcd == 0;
        if (c.compatible) {
          const uint64_t m = order / c.gcd;
          c.reduced_modulus = m;
          const uint64_t rr = (c.denominator / c.gcd) % m, nn = (c.numerator / c.gcd) % m;
          uint64_t inv = 0, x0 = 0;
          DATAMUNGE_TRY(inverse(&ctx, rr, m, &inv));
          DATAMUNGE_TRY(product(&ctx, nn, inv, m, &x0));
          for (uint64_t k = 0; k < c.gcd; ++k) {
            const uint64_t candidate = x0 + k * m;
            DATAMUNGE_TRY(action(&ctx, &r->work.candidate_tests));
            uint64_t v;
            DATAMUNGE_TRY(power(&ctx, g, candidate, p, &v));
            if (v == h) {
              r->exponent = (long long)candidate;
              r->found = true;
              c.resolved = true;
              break;
            }
          }
        }
      }
      if (collisions) {
        DATAMUNGE_TRY(record(&ctx));
        DATAMUNGE_TRY(vec_push(collisions, &c, sizeof c));
      }
      if (r->found) return DATAMUNGE_OK;
      break;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Ascending trial-division factorization of the order. */
static datamunge_status factors(uint64_t n, Context* ctx, Vec* out) {
  for (uint64_t d = 2; d <= n / d; ++d) {
    DATAMUNGE_TRY(action(ctx, &ctx->work->factor_trials));
    if (n % d == 0) {
      unsigned e = 0;
      uint64_t pw = 1;
      do {
        n /= d;
        pw *= d;
        ++e;
      } while (n % d == 0);
      const datamunge_algorithms_PohligFactor f = {d, e, pw};
      DATAMUNGE_TRY(vec_push(out, &f, sizeof f));
    }
  }
  if (n > 1) {
    const datamunge_algorithms_PohligFactor f = {n, 1, n};
    DATAMUNGE_TRY(vec_push(out, &f, sizeof f));
  }
  return DATAMUNGE_OK;
}

/** @brief Linear digit search. */
static datamunge_status small_log(uint64_t base, uint64_t target, uint64_t p, uint64_t q, Context* ctx,
                                  long long* out) {
  uint64_t cur = 1;
  for (uint64_t j = 0; j < q; ++j) {
    DATAMUNGE_TRY(action(ctx, &ctx->work->small_log_tests));
    if (cur == target) {
      *out = (long long)j;
      return DATAMUNGE_OK;
    }
    DATAMUNGE_TRY(product(ctx, cur, base, p, &cur));
  }
  *out = -1;
  return DATAMUNGE_OK;
}

/** @brief Pohlig-Hellman; records when @p capture. Factor records land in @p fs always (freed by caller). */
static datamunge_status pohlig(uint64_t g, uint64_t h, uint64_t p, uint64_t order,
                               datamunge_algorithms_DiscreteLogOptions options, datamunge_algorithms_DiscreteLogRun* r,
                               Vec* fs, bool capture, Vec* digits, Vec* merges) {
  init_run(r);
  Context ctx = {options, &r->work, 0};
  DATAMUNGE_TRY(validate(&g, &h, p, order, &ctx));
  DATAMUNGE_TRY(factors(order, &ctx, fs));
  const datamunge_algorithms_PohligFactor* f = (const datamunge_algorithms_PohligFactor*)fs->data;
  for (size_t i = 0; i < fs->size; ++i) {
    uint64_t v;
    DATAMUNGE_TRY(power(&ctx, g, order / f[i].prime, p, &v));
    if (v == 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Pohlig-Hellman requires exact declared base order");
  }
  uint64_t crt_x = 0, crt_mod = 1;
  for (size_t i = 0; i < fs->size; ++i) {
    const uint64_t q = f[i].prime;
    uint64_t gamma, ginv;
    DATAMUNGE_TRY(power(&ctx, g, order / q, p, &gamma));
    DATAMUNGE_TRY(power(&ctx, g, order - 1, p, &ginv));
    uint64_t xi = 0, qk = 1;
    for (unsigned k = 0; k < f[i].exponent; ++k) {
      const uint64_t before = xi;
      uint64_t gpow, hg, target;
      DATAMUNGE_TRY(power(&ctx, ginv, xi, p, &gpow));
      DATAMUNGE_TRY(product(&ctx, h, gpow, p, &hg));
      DATAMUNGE_TRY(power(&ctx, hg, order / (qk * q), p, &target));
      const size_t tests_before = r->work.small_log_tests;
      long long digit;
      DATAMUNGE_TRY(small_log(gamma, target, p, q, &ctx, &digit));
      if (digit >= 0) xi += (uint64_t)digit * qk;
      if (capture) {
        DATAMUNGE_TRY(record(&ctx));
        const datamunge_algorithms_PohligDigit d = {q,      k,     qk, before, target,
                                                    digit,  r->work.small_log_tests - tests_before, xi};
        DATAMUNGE_TRY(vec_push(digits, &d, sizeof d));
      }
      if (digit < 0) return DATAMUNGE_OK;
      qk *= q;
    }
    uint64_t inv = 0, multiplier = 0;
    DATAMUNGE_TRY(inverse(&ctx, crt_mod % f[i].power, f[i].power, &inv));
    const uint64_t offset = submod(xi % f[i].power, crt_x % f[i].power, f[i].power);
    DATAMUNGE_TRY(product(&ctx, offset, inv, f[i].power, &multiplier));
    /* after = crt_x + crt_mod * multiplier and combined = crt_mod * power, both exact in 128 bits */
    uint64_t m_lo, c_lo;
    uint64_t m_hi = datamunge_mul64(crt_mod, multiplier, &m_lo);
    const uint64_t c_hi = datamunge_mul64(crt_mod, f[i].power, &c_lo);
    const uint64_t a_lo = m_lo + crt_x;
    const uint64_t a_hi = m_hi + (a_lo < m_lo ? 1u : 0u);
    const bool after_ge_combined = a_hi > c_hi || (a_hi == c_hi && a_lo >= c_lo);
    const bool combined_gt_order = c_hi != 0 || c_lo > order;
    if (after_ge_combined || combined_gt_order)
      return datamunge_error(DATAMUNGE_OVERFLOW, "Pohlig-Hellman CRT invariant");
    if (capture) {
      DATAMUNGE_TRY(record(&ctx));
      const datamunge_algorithms_PohligMerge mg = {f[i].power, xi, crt_x, crt_mod, a_lo, c_lo};
      DATAMUNGE_TRY(vec_push(merges, &mg, sizeof mg));
    }
    crt_x = a_lo;
    crt_mod = c_lo;
  }
  const uint64_t candidate = crt_x % order;
  uint64_t v;
  DATAMUNGE_TRY(power(&ctx, g, candidate, p, &v));
  if (v == h) {
    r->exponent = (long long)candidate;
    r->found = true;
  }
  return DATAMUNGE_OK;
}

/** @brief First-collision walk; records into @p steps when non-NULL. */
static datamunge_status first(uint64_t g, uint64_t h, uint64_t p, uint64_t order, uint64_t a, uint64_t b, size_t cap,
                              datamunge_algorithms_DiscreteLogOptions options,
                              datamunge_algorithms_RhoLogCollisionWalk* t, Vec* steps) {
  memset(t, 0, sizeof *t);
  Context ctx = {options, &t->work, 0};
  DATAMUNGE_TRY(validate(&g, &h, p, order, &ctx));
  DATAMUNGE_TRY(initial(g, h, p, order, a, b, &ctx, &t->tortoise));
  t->hare = t->tortoise;
  for (size_t i = 0; i < cap; ++i) {
    DATAMUNGE_TRY(step(&t->tortoise, g, h, p, order, &ctx, steps, 0, i + 1, false));
    DATAMUNGE_TRY(step(&t->hare, g, h, p, order, &ctx, steps, 0, i + 1, true));
    DATAMUNGE_TRY(step(&t->hare, g, h, p, order, &ctx, steps, 0, i + 1, true));
    ++t->iterations;
    if (t->tortoise.value == t->hare.value) {
      t->collided = true;
      ++t->work.collisions;
      break;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_algorithms_DiscreteLogOptions datamunge_algorithms_DiscreteLogOptions_default(void) {
  const datamunge_algorithms_DiscreteLogOptions o = {1000000, 1000000, 40};
  return o;
}

void datamunge_algorithms_RhoLogTrace_free(datamunge_algorithms_RhoLogTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  datamunge_free(trace->collisions);
  memset(trace, 0, sizeof *trace);
}

void datamunge_algorithms_PohligHellmanTrace_free(datamunge_algorithms_PohligHellmanTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->factors);
  datamunge_free(trace->digits);
  datamunge_free(trace->merges);
  memset(trace, 0, sizeof *trace);
}

void datamunge_algorithms_RhoLogCollisionWalk_free(datamunge_algorithms_RhoLogCollisionWalk* walk) {
  if (!walk) return;
  datamunge_free(walk->steps);
  memset(walk, 0, sizeof *walk);
}

datamunge_status datamunge_algorithms_pollard_rho_log(uint64_t g, uint64_t h, uint64_t p, uint64_t order,
                                                      long long* out) {
  datamunge_algorithms_DiscreteLogRun r;
  DATAMUNGE_TRY(rho(g, h, p, order, datamunge_algorithms_DiscreteLogOptions_default(), &r, NULL, NULL));
  *out = r.exponent;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_pollard_rho_log_run(uint64_t g, uint64_t h, uint64_t p, uint64_t order,
                                                          datamunge_algorithms_DiscreteLogOptions options,
                                                          datamunge_algorithms_DiscreteLogRun* out) {
  datamunge_algorithms_DiscreteLogRun r;
  DATAMUNGE_TRY(rho(g, h, p, order, options, &r, NULL, NULL));
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_pollard_rho_log_trace(uint64_t g, uint64_t h, uint64_t p, uint64_t order,
                                                            datamunge_algorithms_DiscreteLogOptions options,
                                                            datamunge_algorithms_RhoLogTrace* out) {
  Vec steps = {NULL, 0, 0}, collisions = {NULL, 0, 0};
  datamunge_algorithms_DiscreteLogRun r;
  const datamunge_status s = rho(g, h, p, order, options, &r, &steps, &collisions);
  if (s != DATAMUNGE_OK) {
    datamunge_free(steps.data);
    datamunge_free(collisions.data);
    return s;
  }
  out->run = r;
  out->steps = (datamunge_algorithms_RhoLogStep*)steps.data;
  out->step_count = steps.size;
  out->collisions = (datamunge_algorithms_RhoLogCollision*)collisions.data;
  out->collision_count = collisions.size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_pohlig_hellman_log(uint64_t g, uint64_t h, uint64_t p, uint64_t order,
                                                         long long* out) {
  datamunge_algorithms_DiscreteLogRun r;
  DATAMUNGE_TRY(datamunge_algorithms_pohlig_hellman_run(g, h, p, order,
                                                        datamunge_algorithms_DiscreteLogOptions_default(), &r));
  *out = r.exponent;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_pohlig_hellman_run(uint64_t g, uint64_t h, uint64_t p, uint64_t order,
                                                         datamunge_algorithms_DiscreteLogOptions options,
                                                         datamunge_algorithms_DiscreteLogRun* out) {
  Vec fs = {NULL, 0, 0};
  datamunge_algorithms_DiscreteLogRun r;
  const datamunge_status s = pohlig(g, h, p, order, options, &r, &fs, false, NULL, NULL);
  datamunge_free(fs.data);
  if (s == DATAMUNGE_OK) *out = r;
  return s;
}

datamunge_status datamunge_algorithms_pohlig_hellman_trace(uint64_t g, uint64_t h, uint64_t p, uint64_t order,
                                                           datamunge_algorithms_DiscreteLogOptions options,
                                                           datamunge_algorithms_PohligHellmanTrace* out) {
  Vec fs = {NULL, 0, 0}, digits = {NULL, 0, 0}, merges = {NULL, 0, 0};
  datamunge_algorithms_DiscreteLogRun r;
  const datamunge_status s = pohlig(g, h, p, order, options, &r, &fs, true, &digits, &merges);
  if (s != DATAMUNGE_OK) {
    datamunge_free(fs.data);
    datamunge_free(digits.data);
    datamunge_free(merges.data);
    return s;
  }
  out->run = r;
  out->factors = (datamunge_algorithms_PohligFactor*)fs.data;
  out->factor_count = fs.size;
  out->digits = (datamunge_algorithms_PohligDigit*)digits.data;
  out->digit_count = digits.size;
  out->merges = (datamunge_algorithms_PohligMerge*)merges.data;
  out->merge_count = merges.size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_pollard_rho_log_first_collision(
    uint64_t g, uint64_t h, uint64_t p, uint64_t order, uint64_t a, uint64_t b, size_t max_iterations,
    datamunge_algorithms_DiscreteLogOptions options, datamunge_algorithms_RhoLogCollisionWalk* out) {
  Vec steps = {NULL, 0, 0};
  datamunge_algorithms_RhoLogCollisionWalk t;
  const datamunge_status s = first(g, h, p, order, a, b, max_iterations, options, &t, &steps);
  if (s != DATAMUNGE_OK) {
    datamunge_free(steps.data);
    return s;
  }
  t.steps = (datamunge_algorithms_RhoLogStep*)steps.data;
  t.step_count = steps.size;
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_pollard_rho_log_collision_study(datamunge_algorithms_RhoLogCollisionStudy* out) {
  static const uint64_t settings[DATAMUNGE_ALGORITHMS_RHO_LOG_STUDY_ROWS][2] = {
      {1019, 2}, {2039, 7}, {5087, 5}, {10007, 5}, {20707, 5}, {50021, 3}};
  for (size_t row = 0; row < DATAMUNGE_ALGORITHMS_RHO_LOG_STUDY_ROWS; ++row) {
    const uint64_t p = settings[row][0], g = settings[row][1];
    size_t completed = 0, total = 0, legacy = 0;
    for (uint64_t trial = 0; trial < 40; ++trial) {
      const uint64_t secret = (1234567ULL * (trial + 1)) % (p - 1);
      uint64_t h;
      DATAMUNGE_TRY(datamunge_algorithms_mod_pow(g, secret, p, &h));
      datamunge_algorithms_RhoLogCollisionWalk walk;
      DATAMUNGE_TRY(first(g, h, p, p - 1, 1 + trial % (p - 2), 1, 100000,
                          datamunge_algorithms_DiscreteLogOptions_default(), &walk, NULL));
      completed += walk.collided;
      total += walk.iterations;
      legacy += walk.collided ? walk.iterations - 1 : walk.iterations;
    }
    datamunge_algorithms_RhoLogCollisionStudy* s = &out[row];
    s->prime = p;
    s->base = g;
    s->declared_order = p - 1;
    s->trials = 40;
    s->collided = completed;
    s->mean_iterations = (double)total / 40;
    s->mean_legacy_index = (double)legacy / 40;
  }
  return DATAMUNGE_OK;
}
