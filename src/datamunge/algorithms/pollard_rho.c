/** @file pollard_rho.c
 *  @brief Brent's rho with histories and orbit walks (see pollard_rho.h). */
#include <datamunge/algorithms/miller_rabin.h>
#include <datamunge/algorithms/pollard_rho.h>
#include <datamunge/base/alloc.h>

#include <string.h>

#include "../base/platform/int128.h"
#include "../base/u64map.h"

/** @brief (v^2 + c) mod n for v, c < n, without wraparound. */
static uint64_t polynomial(uint64_t v, uint64_t c, uint64_t n) {
  const uint64_t sq = datamunge_mulmod64(v, v, n);
  const uint64_t s = sq + c;
  return (s < sq || s >= n) ? s - n : s;
}

static uint64_t gcd_u64(uint64_t a, uint64_t b) {
  while (b) {
    const uint64_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

static datamunge_status increment(size_t* n) {
  if (*n == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "rho counter range");
  ++*n;
  return DATAMUNGE_OK;
}

/** @brief Grows an array to hold one more element. */
static datamunge_status reserve(void** data, size_t count, size_t* cap, size_t elem) {
  if (count < *cap) return DATAMUNGE_OK;
  const size_t grown = *cap ? *cap * 2 : 16;
  if (grown > SIZE_MAX / elem) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  void* q = datamunge_realloc(*data, grown * elem);
  if (!q) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  *data = q;
  *cap = grown;
  return DATAMUNGE_OK;
}

/** @brief Per-call context. */
typedef struct Context {
  datamunge_algorithms_RhoFactorOptions options;  /**< Limits. */
  datamunge_algorithms_RhoFactorWork* work;       /**< Counters. */
  datamunge_algorithms_RhoFactorHistory* history; /**< History, or NULL. */
  size_t records;                                 /**< Admitted records. */
  size_t evaluation_cap, gcd_cap, split_cap;      /**< Capacities. */
} Context;

static datamunge_status record(Context* ctx) {
  if (ctx->records == SIZE_MAX || (ctx->options.max_trace_records && ctx->records >= ctx->options.max_trace_records))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "rho history policy");
  ++ctx->records;
  return DATAMUNGE_OK;
}

static datamunge_status evaluate(Context* ctx, uint64_t v, uint64_t c, uint64_t n,
                                 datamunge_algorithms_RhoFactorPhase phase, uint64_t* out) {
  if (ctx->work->evaluations == SIZE_MAX ||
      (ctx->options.max_evaluations && ctx->work->evaluations >= ctx->options.max_evaluations))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "rho evaluation policy");
  if (ctx->history) DATAMUNGE_TRY(record(ctx));
  const uint64_t next = polynomial(v, c, n);
  ++ctx->work->evaluations;
  if (ctx->history) {
    datamunge_algorithms_RhoFactorHistory* h = ctx->history;
    DATAMUNGE_TRY(reserve((void**)&h->evaluations, h->evaluation_count, &ctx->evaluation_cap,
                          sizeof(datamunge_algorithms_RhoFactorEvaluation)));
    datamunge_algorithms_RhoFactorEvaluation* e = &h->evaluations[h->evaluation_count++];
    e->modulus = n;
    e->constant = c;
    e->before = v;
    e->after = next;
    e->phase = phase;
  }
  *out = next;
  return DATAMUNGE_OK;
}

static datamunge_status prime(Context* ctx, uint64_t n, bool* out) {
  DATAMUNGE_TRY(increment(&ctx->work->primality_calls));
  *out = datamunge_algorithms_is_probable_prime(n);
  return DATAMUNGE_OK;
}

static datamunge_status gcd_step(Context* ctx, uint64_t n, uint64_t c, uint64_t x, uint64_t y, uint64_t q,
                                 uint64_t steps, bool fallback, uint64_t* out) {
  if (ctx->history) DATAMUNGE_TRY(record(ctx));
  DATAMUNGE_TRY(increment(&ctx->work->gcd_calls));
  const uint64_t d = gcd_u64(q, n);
  if (ctx->history) {
    datamunge_algorithms_RhoFactorHistory* h = ctx->history;
    DATAMUNGE_TRY(reserve((void**)&h->gcds, h->gcd_count, &ctx->gcd_cap, sizeof(datamunge_algorithms_RhoFactorGcd)));
    datamunge_algorithms_RhoFactorGcd* g = &h->gcds[h->gcd_count++];
    g->modulus = n;
    g->constant = c;
    g->x = x;
    g->y = y;
    g->product = q;
    g->divisor = d;
    g->steps = steps;
    g->fallback = fallback;
  }
  *out = d;
  return DATAMUNGE_OK;
}

static datamunge_status split(uint64_t n, Context* ctx, uint64_t* out) {
  if (n < 2) {
    *out = n;
    return DATAMUNGE_OK;
  }
  if (n % 2 == 0) {
    *out = 2;
    return DATAMUNGE_OK;
  }
  bool is_prime;
  DATAMUNGE_TRY(prime(ctx, n, &is_prime));
  if (is_prime) {
    *out = n;
    return DATAMUNGE_OK;
  }
  for (uint64_t c = 1; c < n; ++c) {
    DATAMUNGE_TRY(increment(&ctx->work->attempts));
    uint64_t x = 2, y = 2, ys = 2, q = 1, d = 1, r = 1;
    do {
      x = y;
      for (uint64_t i = 0; i < r; ++i) DATAMUNGE_TRY(evaluate(ctx, y, c, n, DATAMUNGE_ALGORITHMS_RHO_ADVANCE, &y));
      uint64_t k = 0;
      while (k < r && d == 1) {
        ys = y;
        const uint64_t rest = r - k;
        const uint64_t steps = rest < 128 ? rest : 128;
        for (uint64_t i = 0; i < steps; ++i) {
          DATAMUNGE_TRY(evaluate(ctx, y, c, n, DATAMUNGE_ALGORITHMS_RHO_BATCH, &y));
          q = datamunge_mulmod64(q, x < y ? y - x : x - y, n);
          DATAMUNGE_TRY(increment(&ctx->work->batch_products));
        }
        DATAMUNGE_TRY(gcd_step(ctx, n, c, x, y, q, steps, false, &d));
        k += steps;
      }
      DATAMUNGE_TRY(increment(&ctx->work->radius_doublings));
      if (r > UINT64_MAX / 2) {
        if (d == 1) return datamunge_error(DATAMUNGE_OVERFLOW, "rho radius cannot advance");
        r = 0;
      } else
        r *= 2;
    } while (d == 1);
    if (d == n) {
      do {
        DATAMUNGE_TRY(evaluate(ctx, ys, c, n, DATAMUNGE_ALGORITHMS_RHO_FALLBACK, &ys));
        DATAMUNGE_TRY(gcd_step(ctx, n, c, x, ys, x < ys ? ys - x : x - ys, 1, true, &d));
      } while (d == 1);
    }
    if (d > 1 && d < n) {
      *out = d;
      return DATAMUNGE_OK;
    }
  }
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "rho exhausted native constants");
}

/** @brief Factor list under construction. */
typedef struct Factors {
  uint64_t* data; /**< Factors. */
  size_t count;   /**< Number of factors. */
  size_t cap;     /**< Capacity. */
} Factors;

static datamunge_status push_factor(Factors* f, uint64_t v) {
  DATAMUNGE_TRY(reserve((void**)&f->data, f->count, &f->cap, sizeof(uint64_t)));
  f->data[f->count++] = v;
  return DATAMUNGE_OK;
}

static datamunge_status recursive(uint64_t n, Factors* out, Context* ctx) {
  if (n == 1) return DATAMUNGE_OK;
  bool is_prime;
  DATAMUNGE_TRY(prime(ctx, n, &is_prime));
  if (is_prime) return push_factor(out, n);
  uint64_t d;
  DATAMUNGE_TRY(split(n, ctx, &d));
  if (d <= 1 || d >= n || n % d) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "rho proper-split invariant");
  if (ctx->history) {
    DATAMUNGE_TRY(record(ctx));
    datamunge_algorithms_RhoFactorHistory* h = ctx->history;
    DATAMUNGE_TRY(reserve((void**)&h->splits, h->split_count, &ctx->split_cap, sizeof(datamunge_algorithms_RhoFactorSplit)));
    h->splits[h->split_count].composite = n;
    h->splits[h->split_count].divisor = d;
    ++h->split_count;
  }
  DATAMUNGE_TRY(recursive(d, out, ctx));
  return recursive(n / d, out, ctx);
}

static void history_free(datamunge_algorithms_RhoFactorHistory* h) {
  datamunge_free(h->evaluations);
  datamunge_free(h->gcds);
  datamunge_free(h->splits);
  memset(h, 0, sizeof *h);
}

datamunge_algorithms_RhoFactorOptions datamunge_algorithms_RhoFactorOptions_default(void) {
  datamunge_algorithms_RhoFactorOptions o;
  o.max_evaluations = 10000000;
  o.max_trace_records = 1000000;
  return o;
}

void datamunge_algorithms_RhoFactorTrace_free(datamunge_algorithms_RhoFactorTrace* t) {
  if (!t) return;
  history_free(&t->history);
  memset(t, 0, sizeof *t);
}

void datamunge_algorithms_FactorizationTrace_free(datamunge_algorithms_FactorizationTrace* t) {
  if (!t) return;
  datamunge_free(t->factors);
  history_free(&t->history);
  memset(t, 0, sizeof *t);
}

void datamunge_algorithms_RhoPolynomialWalk_free(datamunge_algorithms_RhoPolynomialWalk* w) {
  if (!w) return;
  datamunge_free(w->states);
  datamunge_free(w->projected);
  memset(w, 0, sizeof *w);
}

datamunge_status datamunge_algorithms_pollard_rho_factor_trace(uint64_t n,
                                                               const datamunge_algorithms_RhoFactorOptions* options,
                                                               bool capture, datamunge_algorithms_RhoFactorTrace* out) {
  datamunge_algorithms_RhoFactorTrace t;
  memset(&t, 0, sizeof t);
  Context ctx;
  memset(&ctx, 0, sizeof ctx);
  ctx.options = options ? *options : datamunge_algorithms_RhoFactorOptions_default();
  ctx.work = &t.work;
  ctx.history = capture ? &t.history : NULL;
  const datamunge_status st = split(n, &ctx, &t.factor);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_RhoFactorTrace_free(&t);
    memset(out, 0, sizeof *out);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_factorize_trace(uint64_t n, const datamunge_algorithms_RhoFactorOptions* options,
                                                      bool capture, datamunge_algorithms_FactorizationTrace* out) {
  if (n == 0) {
    memset(out, 0, sizeof *out);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "factorize: zero has no prime factorization");
  }
  datamunge_algorithms_FactorizationTrace t;
  memset(&t, 0, sizeof t);
  Context ctx;
  memset(&ctx, 0, sizeof ctx);
  ctx.options = options ? *options : datamunge_algorithms_RhoFactorOptions_default();
  ctx.work = &t.work;
  ctx.history = capture ? &t.history : NULL;
  Factors f = {NULL, 0, 0};
  datamunge_status st = DATAMUNGE_OK;
  while (n % 2 == 0 && st == DATAMUNGE_OK) {
    st = push_factor(&f, 2);
    n /= 2;
    if (st == DATAMUNGE_OK) st = increment(&t.work.peeled_twos);
  }
  if (st == DATAMUNGE_OK) st = recursive(n, &f, &ctx);
  if (st != DATAMUNGE_OK) {
    datamunge_free(f.data);
    datamunge_algorithms_FactorizationTrace_free(&t);
    memset(out, 0, sizeof *out);
    return st;
  }
  /* Insertion sort (at most 64 factors; the sorted order is unique). */
  for (size_t i = 1; i < f.count; ++i) {
    const uint64_t v = f.data[i];
    size_t j = i;
    while (j > 0 && f.data[j - 1] > v) {
      f.data[j] = f.data[j - 1];
      --j;
    }
    f.data[j] = v;
  }
  t.factors = f.data;
  t.factor_count = f.count;
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_rho_polynomial_walk(uint64_t n, uint64_t c, uint64_t start, size_t count,
                                                          uint64_t projection, size_t cap,
                                                          datamunge_algorithms_RhoPolynomialWalk* out) {
  memset(out, 0, sizeof *out);
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rho orbit modulus >=2 required");
  if (projection == 0) projection = n;
  if (projection < 2 || n % projection)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rho orbit projection must divide modulus");
  if (count > SIZE_MAX / 2 || (cap && 2 * count > cap)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "rho orbit history policy");
  datamunge_algorithms_RhoPolynomialWalk t;
  memset(&t, 0, sizeof t);
  if (count) {
    if (count > SIZE_MAX / sizeof(uint64_t)) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    t.states = (uint64_t*)datamunge_alloc(count * sizeof(uint64_t));
    t.projected = (uint64_t*)datamunge_alloc(count * sizeof(uint64_t));
    if (!t.states || !t.projected) {
      datamunge_algorithms_RhoPolynomialWalk_free(&t);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    }
  }
  datamunge_u64map seen;
  datamunge_u64map_init(&seen);
  uint64_t x = start % n;
  c %= n;
  for (size_t i = 0; i < count; ++i) {
    t.states[i] = x;
    const uint64_t residue = x % projection;
    t.projected[i] = residue;
    t.count = i + 1;
    if (!t.repeated) {
      size_t first = 0;
      int inserted = 0;
      const datamunge_status st = datamunge_u64map_emplace(&seen, residue, i, &first, &inserted);
      if (st != DATAMUNGE_OK) {
        datamunge_u64map_free(&seen);
        datamunge_algorithms_RhoPolynomialWalk_free(&t);
        return st;
      }
      if (!inserted) {
        t.repeated = true;
        t.cycle_head = first;
        t.period = i - first;
      }
    }
    if (i + 1 < count) x = polynomial(x, c, n);
  }
  datamunge_u64map_free(&seen);
  *out = t;
  return DATAMUNGE_OK;
}
