/** @file quadratic_sieve.c
 *  @brief Shared bounded quadratic-sieve producer behind datamunge/algorithms/quadratic_sieve.h.
 *
 *  Q(x) = x^2 - n is positive for every sieved x (x >= floor(sqrt(n)) + 1), so the 128-bit values
 *  are kept as unsigned (hi, lo) pairs with exact division by small primes. */
#include <datamunge/algorithms/quadratic_sieve.h>
#include <datamunge/algorithms/tonelli_shanks.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

#include "../base/platform/int128.h"

typedef uint64_t u64;

/** @brief Unsigned 128-bit value. */
typedef struct qs_u128 {
  u64 hi; /**< High word. */
  u64 lo; /**< Low word. */
} qs_u128;

/** @brief x * x - n (x * x > n). */
static qs_u128 q_value(u64 x, u64 n) {
  qs_u128 r;
  r.hi = datamunge_mul64(x, x, &r.lo);
  if (r.lo < n) --r.hi;
  r.lo -= n;
  return r;
}

/** @brief q mod p for 0 < p < 2^32. */
static u64 q_mod(qs_u128 q, u64 p) {
  u64 r = q.hi % p;
  r = ((r << 32) | (q.lo >> 32)) % p;
  return ((r << 32) | (q.lo & 0xffffffffu)) % p;
}

/** @brief q / p for 0 < p < 2^32. */
static qs_u128 q_div(qs_u128 q, u64 p) {
  qs_u128 out;
  out.hi = q.hi / p;
  u64 r = q.hi % p;
  const u64 mid = (r << 32) | (q.lo >> 32);
  const u64 q1 = mid / p;
  r = mid % p;
  const u64 low = (r << 32) | (q.lo & 0xffffffffu);
  out.lo = (q1 << 32) | (low / p);
  return out;
}

static bool q_is_zero(qs_u128 q) { return q.hi == 0 && q.lo == 0; }
static bool q_is_one(qs_u128 q) { return q.hi == 0 && q.lo == 1; }

static u64 powmod(u64 a, u64 e, u64 m) {
  u64 r = 1 % m;
  a %= m;
  while (e) {
    if (e & 1) r = datamunge_mulmod64(r, a, m);
    a = datamunge_mulmod64(a, a, m);
    e >>= 1;
  }
  return r;
}

static u64 gcd_u64(u64 a, u64 b) {
  while (b) {
    const u64 t = a % b;
    a = b;
    b = t;
  }
  return a;
}

/** @brief Exact floor square root (floating seed corrected by quotient comparisons). */
static u64 isqrt_u64(u64 n) {
  if (n == 0) return 0;
  u64 x = (u64)sqrt((double)n);
  while (x > 0 && x > n / x) --x;
  while ((x + 1) <= n / (x + 1) && (x + 1) * (x + 1) <= n) ++x;
  return x;
}

static int legendre(u64 a, u64 p) {
  const u64 r = powmod(a % p, (p - 1) / 2, p);
  return r == 0 ? 0 : (r == 1 ? 1 : -1);
}

datamunge_algorithms_QuadraticSieveOptions datamunge_algorithms_QuadraticSieveOptions_default(void) {
  datamunge_algorithms_QuadraticSieveOptions o = {0, 0, 120, 10000000, 1000000};
  return o;
}

void datamunge_algorithms_QuadraticSieveResult_free(datamunge_algorithms_QuadraticSieveResult* r) {
  if (!r) return;
  datamunge_free(r->factor_base);
  if (r->relations)
    for (size_t i = 0; i < r->relation_count; ++i) datamunge_free(r->relations[i].exponents);
  datamunge_free(r->relations);
  if (r->dependencies)
    for (size_t i = 0; i < r->dependency_count; ++i) datamunge_free(r->dependencies[i].members);
  datamunge_free(r->dependencies);
  memset(r, 0, sizeof *r);
}

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "quadratic_sieve: out of memory"); }

/** @brief Working state of one run. */
typedef struct qs_state {
  const datamunge_algorithms_QuadraticSieveOptions* o;
  datamunge_algorithms_QuadraticSieveResult* res;
  size_t history;       /**< Captured entries so far. */
  size_t rel_cap;       /**< Capacity of res->relations. */
  size_t dep_cap;       /**< Capacity of res->dependencies. */
} qs_state;

static datamunge_status admit(qs_state* st, size_t cost) {
  const size_t cap = st->o->max_trace_entries;
  if (cost > SIZE_MAX - st->history || (cap && (st->history > cap || cost > cap - st->history)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "quadratic_sieve: history policy");
  st->history += cost;
  return DATAMUNGE_OK;
}

/** @brief Grows an array of @p elem-sized items to hold one more than @p count. */
static datamunge_status grow(void** p, size_t* cap, size_t count, size_t elem) {
  if (count < *cap) return DATAMUNGE_OK;
  const size_t nc = *cap ? *cap * 2 : 8;
  void* q = datamunge_realloc(*p, nc * elem);
  if (!q) return oom();
  *p = q;
  *cap = nc;
  return DATAMUNGE_OK;
}

static datamunge_status set_base(datamunge_algorithms_QuadraticSieveResult* res, const u64* fb, size_t count) {
  datamunge_free(res->factor_base);
  res->factor_base = (u64*)datamunge_alloc((count ? count : 1) * sizeof(u64));
  if (!res->factor_base) return oom();
  if (count) memcpy(res->factor_base, fb, count * sizeof(u64));
  res->factor_base_size = count;
  return DATAMUNGE_OK;
}

static void finish(datamunge_algorithms_QuadraticSieveResult* r, u64 n, u64 factor) {
  r->factor = factor;
  r->found = factor > 1 && factor < n && n % factor == 0;
}

#define QS_TRY(expr)                    \
  do {                                  \
    if ((status = (expr)) != DATAMUNGE_OK) goto fail; \
  } while (0)

static datamunge_status solve(u64 n, const datamunge_algorithms_QuadraticSieveOptions* opt, bool capture,
                              datamunge_algorithms_QuadraticSieveResult* out) {
  datamunge_algorithms_QuadraticSieveOptions defaults = datamunge_algorithms_QuadraticSieveOptions_default();
  const datamunge_algorithms_QuadraticSieveOptions* o = opt ? opt : &defaults;
  memset(out, 0, sizeof *out);
  if (n < 2 || o->factor_base_bound == 1 || o->factor_base_bound > 6000 || o->window_size > 1000000 ||
      o->max_windows > 1000000)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "quadratic_sieve: invalid integer or hard policy");
  datamunge_algorithms_QuadraticSieveResult r;
  memset(&r, 0, sizeof r);
  r.factor = n;
  qs_state st = {o, &r, 0, 0, 0};
  datamunge_status status = DATAMUNGE_OK;
  u64* fb = NULL;
  char* comp = NULL;
  u64(*roots)[2] = NULL;
  bool* has_two = NULL;
  u64* rel_x = NULL;
  int** rel_exps = NULL;
  size_t rel_count = 0;
  u64 *pv = NULL, *compv = NULL, *pivot_vec = NULL, *pivot_comp = NULL;
  bool* pivot_used = NULL;
  qs_u128* q = NULL;
  int* exps = NULL;
  int* esum = NULL;
  size_t* members = NULL;
  int fbs = 0;

  if (n % 2 == 0) {
    finish(&r, n, 2);
    *out = r;
    return DATAMUNGE_OK;
  }
  const u64 root = isqrt_u64(n);
  if (root * root == n) {
    finish(&r, n, root);
    *out = r;
    return DATAMUNGE_OK;
  }
  {
    const double ln = log((double)n);
    const double Lb = exp(0.5 * sqrt(ln * log(ln)));
    int B = (int)(Lb * 2.0);
    if (B < 60) B = 60;
    if (B > 6000) B = 6000;
    if (o->factor_base_bound) B = (int)o->factor_base_bound;
    fb = (u64*)datamunge_alloc((size_t)(B + 1) * sizeof(u64));
    comp = (char*)datamunge_alloc((size_t)B + 1);
    if (!fb || !comp) QS_TRY(oom());
    memset(comp, 0, (size_t)B + 1);
    fb[fbs++] = 2;
    for (int p = 3; p <= B; p += 2) {
      if (comp[p]) continue;
      for (int m = p * p; m <= B; m += p) comp[m] = 1;
      if (n % (u64)p == 0) {
        QS_TRY(set_base(&r, fb, (size_t)fbs));
        finish(&r, n, (u64)p);
        goto done;
      }
      if (legendre(n, (u64)p) == 1) fb[fbs++] = (u64)p;
    }
  }
  QS_TRY(set_base(&r, fb, (size_t)fbs));
  {
    const u64 s = root + 1; /* ceil(sqrt(n)) */
    roots = (u64(*)[2])datamunge_alloc((size_t)fbs * sizeof *roots);
    has_two = (bool*)datamunge_alloc((size_t)fbs);
    if (!roots || !has_two) QS_TRY(oom());
    for (int k = 0; k < fbs; ++k) {
      roots[k][0] = roots[k][1] = 0;
      has_two[k] = false;
    }
    for (int k = 1; k < fbs; ++k) {
      datamunge_algorithms_TonelliRun ts;
      QS_TRY(datamunge_algorithms_tonelli_shanks_run(n % fb[k], fb[k], NULL, false, &ts));
      roots[k][0] = ts.result.root;
      roots[k][1] = (fb[k] - ts.result.root) % fb[k];
      has_two[k] = ts.result.exists;
      datamunge_algorithms_TonelliRun_free(&ts);
    }
    const int words = (fbs + 63) / 64;
    const int needed = fbs + 25;
    const int cwords = (needed + 64) / 64 + 1;
    rel_x = (u64*)datamunge_alloc((size_t)needed * sizeof(u64));
    rel_exps = (int**)datamunge_alloc((size_t)needed * sizeof(int*));
    pv = (u64*)datamunge_alloc((size_t)words * sizeof(u64));
    compv = (u64*)datamunge_alloc((size_t)cwords * sizeof(u64));
    pivot_vec = (u64*)datamunge_alloc((size_t)fbs * (size_t)words * sizeof(u64));
    pivot_comp = (u64*)datamunge_alloc((size_t)fbs * (size_t)cwords * sizeof(u64));
    pivot_used = (bool*)datamunge_alloc((size_t)fbs);
    esum = (int*)datamunge_alloc((size_t)fbs * sizeof(int));
    members = (size_t*)datamunge_alloc((size_t)needed * sizeof(size_t));
    if (!rel_x || !rel_exps || !pv || !compv || !pivot_vec || !pivot_comp || !pivot_used || !esum || !members)
      QS_TRY(oom());
    for (int k = 0; k < fbs; ++k) pivot_used[k] = false;

    const u64 M = o->window_size ? o->window_size : (u64)fbs * 100 + 3000;
    u64 offset = 0;
    while ((int)rel_count < needed && r.windows < o->max_windows) {
      if (M > SIZE_MAX - r.sieve_values ||
          (o->max_sieve_values && (r.sieve_values > o->max_sieve_values || M > o->max_sieve_values - r.sieve_values)))
        QS_TRY(datamunge_error(DATAMUNGE_LENGTH_ERROR, "quadratic_sieve: sieve allocation policy"));
      ++r.windows;
      r.sieve_values += (size_t)M;
      datamunge_free(q);
      q = (qs_u128*)datamunge_alloc((size_t)M * sizeof(qs_u128));
      if (!q) QS_TRY(oom());
      for (u64 i = 0; i < M; ++i) q[i] = q_value(s + offset + i, n);
      for (int k = 1; k < fbs; ++k) {
        if (!has_two[k]) continue;
        const u64 p = fb[k];
        for (int rr = 0; rr < 2; ++rr) {
          const u64 r0 = roots[k][rr];
          const u64 start = s + offset;
          const u64 rem = start % p;
          const u64 add = (r0 + p - rem) % p;
          for (u64 i = add; i < M; i += p) {
            while (q_mod(q[i], p) == 0 && !q_is_zero(q[i])) {
              q[i] = q_div(q[i], p);
              ++r.divisions;
            }
          }
          if (roots[k][0] == roots[k][1]) break;
        }
      }
      for (u64 i = 0; i < M; ++i)
        while ((q[i].lo & 1u) == 0 && !q_is_zero(q[i])) {
          q[i] = q_div(q[i], 2);
          ++r.divisions;
        }

      for (u64 i = 0; i < M && (int)rel_count < needed; ++i) {
        if (!q_is_one(q[i])) continue;
        const u64 x = s + offset + i;
        qs_u128 qq = q_value(x, n);
        exps = (int*)datamunge_alloc((size_t)fbs * sizeof(int));
        if (!exps) QS_TRY(oom());
        for (int k = 0; k < fbs; ++k) {
          exps[k] = 0;
          while (q_mod(qq, fb[k]) == 0) {
            qq = q_div(qq, fb[k]);
            ++exps[k];
            ++r.divisions;
          }
        }
        if (!q_is_one(qq)) { /* not fully smooth (should not happen) */
          datamunge_free(exps);
          exps = NULL;
          continue;
        }
        const int ridx = (int)rel_count;
        for (int w = 0; w < words; ++w) pv[w] = 0;
        for (int w = 0; w < cwords; ++w) compv[w] = 0;
        compv[ridx / 64] |= ((u64)1 << (ridx % 64));
        for (int k = 0; k < fbs; ++k)
          if (exps[k] & 1) pv[k / 64] ^= ((u64)1 << (k % 64));
        ++r.smooth_relations;
        int pivot_column = -1;
        bool independent = false;
        for (int col = 0; col < fbs; ++col) {
          if (!(pv[col / 64] & ((u64)1 << (col % 64)))) continue;
          if (pivot_used[col]) {
            for (int w = 0; w < words; ++w) {
              pv[w] ^= pivot_vec[(size_t)col * (size_t)words + (size_t)w];
              ++r.xor_words;
            }
            for (int w = 0; w < cwords; ++w) {
              compv[w] ^= pivot_comp[(size_t)col * (size_t)cwords + (size_t)w];
              ++r.xor_words;
            }
          } else {
            memcpy(pivot_vec + (size_t)col * (size_t)words, pv, (size_t)words * sizeof(u64));
            memcpy(pivot_comp + (size_t)col * (size_t)cwords, compv, (size_t)cwords * sizeof(u64));
            pivot_used[col] = true;
            pivot_column = col;
            independent = true;
            break;
          }
        }
        if (!independent) {
          u64 X = 1;
          size_t nm = 0;
          for (int k = 0; k < fbs; ++k) esum[k] = 0;
          for (int rr = 0; rr <= ridx; ++rr)
            if (compv[rr / 64] & ((u64)1 << (rr % 64))) members[nm++] = (size_t)rr;
          for (size_t mi = 0; mi < nm; ++mi) {
            const size_t rr = members[mi];
            if ((int)rr == ridx) {
              X = datamunge_mulmod64(X, x % n, n);
              for (int k = 0; k < fbs; ++k) esum[k] += exps[k];
            } else {
              X = datamunge_mulmod64(X, rel_x[rr] % n, n);
              for (int k = 0; k < fbs; ++k) esum[k] += rel_exps[rr][k];
            }
          }
          u64 Y = 1;
          for (int k = 0; k < fbs; ++k) Y = datamunge_mulmod64(Y, powmod(fb[k], (u64)(esum[k] / 2), n), n);
          const u64 xx = X % n, yy = Y % n;
          const u64 d = gcd_u64(xx >= yy ? xx - yy : yy - xx, n);
          ++r.dependency_tests;
          if (capture) {
            QS_TRY(admit(&st, nm + 4));
            QS_TRY(grow((void**)&r.dependencies, &st.dep_cap, r.dependency_count, sizeof *r.dependencies));
            datamunge_algorithms_QuadraticSieveDependency* dep = &r.dependencies[r.dependency_count];
            dep->members = (size_t*)datamunge_alloc((nm ? nm : 1) * sizeof(size_t));
            if (!dep->members) QS_TRY(oom());
            memcpy(dep->members, members, nm * sizeof(size_t));
            dep->member_count = nm;
            dep->X = xx;
            dep->Y = yy;
            dep->gcd = d;
            ++r.dependency_count;
          }
          if (d > 1 && d < n) r.factor = d;
        }
        if (capture) {
          QS_TRY(admit(&st, (size_t)fbs + 2));
          QS_TRY(grow((void**)&r.relations, &st.rel_cap, r.relation_count, sizeof *r.relations));
          datamunge_algorithms_QuadraticSieveRelation* rel = &r.relations[r.relation_count];
          rel->exponents = (unsigned*)datamunge_alloc((size_t)fbs * sizeof(unsigned));
          if (!rel->exponents) QS_TRY(oom());
          for (int k = 0; k < fbs; ++k) rel->exponents[k] = (unsigned)exps[k];
          rel->exponent_count = (size_t)fbs;
          rel->x = x;
          rel->pivot_column = pivot_column;
          ++r.relation_count;
        }
        if (r.factor != n) {
          finish(&r, n, r.factor);
          goto done;
        }
        rel_x[rel_count] = x;
        rel_exps[rel_count] = exps;
        exps = NULL;
        ++rel_count;
      }
      offset += M;
    }
  }
  finish(&r, n, n); /* no primality claim follows from search exhaustion */
done:
  *out = r;
  status = DATAMUNGE_OK;
  goto cleanup;
fail:
  datamunge_algorithms_QuadraticSieveResult_free(&r);
cleanup:
  datamunge_free(fb);
  datamunge_free(comp);
  datamunge_free(roots);
  datamunge_free(has_two);
  datamunge_free(rel_x);
  if (rel_exps)
    for (size_t i = 0; i < rel_count; ++i) datamunge_free(rel_exps[i]);
  datamunge_free(rel_exps);
  datamunge_free(pv);
  datamunge_free(compv);
  datamunge_free(pivot_vec);
  datamunge_free(pivot_comp);
  datamunge_free(pivot_used);
  datamunge_free(q);
  datamunge_free(exps);
  datamunge_free(esum);
  datamunge_free(members);
  return status;
}

datamunge_status datamunge_algorithms_quadratic_sieve_run(uint64_t n,
                                                          const datamunge_algorithms_QuadraticSieveOptions* options,
                                                          datamunge_algorithms_QuadraticSieveResult* out) {
  return solve(n, options, false, out);
}

datamunge_status datamunge_algorithms_quadratic_sieve_trace(uint64_t n,
                                                            const datamunge_algorithms_QuadraticSieveOptions* options,
                                                            datamunge_algorithms_QuadraticSieveResult* out) {
  return solve(n, options, true, out);
}

datamunge_status datamunge_algorithms_quadratic_sieve(uint64_t n, uint64_t* out) {
  datamunge_algorithms_QuadraticSieveResult r;
  DATAMUNGE_TRY(solve(n, NULL, false, &r));
  *out = r.factor;
  datamunge_algorithms_QuadraticSieveResult_free(&r);
  return DATAMUNGE_OK;
}
