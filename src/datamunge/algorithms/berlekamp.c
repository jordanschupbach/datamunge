/** @file berlekamp.c
 *  @brief Berlekamp-Rabin root finding over GF(p) (see berlekamp.h).
 */
#include <datamunge/algorithms/berlekamp.h>
#include <datamunge/base/alloc.h>

#include "../base/platform/int128.h"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

static int64_t mod(int64_t a, int64_t p) { return ((a % p) + p) % p; }

static int64_t mulmod(int64_t a, int64_t b, int64_t p) {
  return (int64_t)datamunge_mulmod64((uint64_t)mod(a, p), (uint64_t)mod(b, p), (uint64_t)p);
}

static int64_t powmod(int64_t a, uint64_t e, int64_t p) {
  int64_t r = 1 % p;
  a = mod(a, p);
  while (e) {
    if (e & 1) r = mulmod(r, a, p);
    a = mulmod(a, a, p);
    e >>= 1;
  }
  return r;
}

static int64_t invmod(int64_t a, int64_t p) { return powmod(a, (uint64_t)(p - 2), p); }

/* ---- polynomials ---- */

typedef struct poly {
  int64_t* c;
  size_t n, cap;
} poly;

static void poly_free(poly* f) {
  datamunge_free(f->c);
  f->c = NULL;
  f->n = f->cap = 0;
}

static bool reserve(poly* f, size_t n) {
  if (n <= f->cap) return true;
  int64_t* c = datamunge_realloc(f->c, n * sizeof *c);
  if (!c) return false;
  f->c = c;
  f->cap = n;
  return true;
}

static bool assign(poly* dst, const int64_t* c, size_t n) {
  if (!reserve(dst, n)) return false;
  if (n) memmove(dst->c, c, n * sizeof *c);
  dst->n = n;
  return true;
}

static void trim(poly* f) {
  while (f->n > 0 && f->c[f->n - 1] == 0) --f->n;
}

static long deg(const poly* f) { return (long)f->n - 1; }

static void reduce(poly* f, int64_t p) {
  for (size_t i = 0; i < f->n; ++i) f->c[i] = mod(f->c[i], p);
  trim(f);
}

/* out = a * b (out distinct from a and b). */
static bool mul(const poly* a, const poly* b, int64_t p, poly* out) {
  out->n = 0;
  if (a->n == 0 || b->n == 0) return true;
  const size_t n = a->n + b->n - 1;
  if (!reserve(out, n)) return false;
  memset(out->c, 0, n * sizeof *out->c);
  out->n = n;
  for (size_t i = 0; i < a->n; ++i)
    if (a->c[i])
      for (size_t j = 0; j < b->n; ++j) out->c[i + j] = mod(out->c[i + j] + mulmod(a->c[i], b->c[j], p), p);
  trim(out);
  return true;
}

/* a = a mod b. */
static void rem(poly* a, const poly* b, int64_t p) {
  reduce(a, p);
  const int64_t iv = invmod(b->c[b->n - 1], p);
  while (deg(a) >= deg(b) && a->n != 0) {
    const size_t sh = (size_t)(deg(a) - deg(b));
    const int64_t c = mulmod(a->c[a->n - 1], iv, p);
    for (size_t i = 0; i < b->n; ++i) a->c[i + sh] = mod(a->c[i + sh] - mulmod(c, b->c[i], p), p);
    trim(a);
  }
}

static void monic(poly* f, int64_t p) {
  reduce(f, p);
  if (f->n == 0) return;
  const int64_t iv = invmod(f->c[f->n - 1], p);
  for (size_t i = 0; i < f->n; ++i) f->c[i] = mulmod(f->c[i], iv, p);
}

/* out = monic gcd(a, b). */
static bool gcd(const poly* a_in, const poly* b_in, int64_t p, poly* out) {
  poly b = {NULL, 0, 0}, r = {NULL, 0, 0};
  bool ok = assign(out, a_in->c, a_in->n) && assign(&b, b_in->c, b_in->n);
  if (ok) {
    reduce(out, p);
    reduce(&b, p);
    while (b.n != 0) {
      if (!assign(&r, out->c, out->n)) {
        ok = false;
        break;
      }
      rem(&r, &b, p);
      /* a = b; b = r */
      poly t = *out;
      *out = b;
      b = r;
      r = t;
    }
    if (ok) monic(out, p);
  }
  poly_free(&b);
  poly_free(&r);
  return ok;
}

/* out = base^e mod m. */
static bool powmod_poly(const poly* base_in, uint64_t e, const poly* m, int64_t p, poly* out) {
  poly base = {NULL, 0, 0}, t = {NULL, 0, 0};
  bool ok = reserve(out, 1) && assign(&base, base_in->c, base_in->n);
  if (ok) {
    out->c[0] = 1;
    out->n = 1;
    rem(&base, m, p);
    while (e && ok) {
      if (e & 1) {
        ok = mul(out, &base, p, &t);
        if (!ok) break;
        rem(&t, m, p);
        poly x = *out;
        *out = t;
        t = x;
      }
      ok = mul(&base, &base, p, &t);
      if (!ok) break;
      rem(&t, m, p);
      poly x = base;
      base = t;
      t = x;
      e >>= 1;
    }
    if (ok) reduce(out, p);
  }
  poly_free(&base);
  poly_free(&t);
  return ok;
}

/* out = f / g. */
static bool quotient(const poly* f, const poly* g, int64_t p, poly* out) {
  poly a = {NULL, 0, 0};
  if (!assign(&a, f->c, f->n)) return false;
  reduce(&a, p);
  const size_t qn = a.n >= g->n ? a.n - g->n + 1 : 0;
  if (!reserve(out, qn ? qn : 1)) {
    poly_free(&a);
    return false;
  }
  if (qn) memset(out->c, 0, qn * sizeof *out->c);
  out->n = qn;
  const int64_t iv = invmod(g->c[g->n - 1], p);
  while (deg(&a) >= deg(g) && a.n != 0) {
    const size_t sh = (size_t)(deg(&a) - deg(g));
    const int64_t c = mulmod(a.c[a.n - 1], iv, p);
    out->c[sh] = c;
    for (size_t i = 0; i < g->n; ++i) a.c[i + sh] = mod(a.c[i + sh] - mulmod(c, g->c[i], p), p);
    trim(&a);
  }
  trim(out);
  poly_free(&a);
  return true;
}

static int cmp_i64(const void* x, const void* y) {
  const int64_t a = *(const int64_t*)x, b = *(const int64_t*)y;
  return a < b ? -1 : (b < a ? 1 : 0);
}

datamunge_status datamunge_algorithms_berlekamp_roots(const int64_t* f_in, size_t size, int64_t p, uint64_t seed,
                                                      int64_t** roots_out, size_t* count) {
  *roots_out = NULL;
  *count = 0;
  if (p <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "berlekamp_roots: p must be positive");
  poly f = {NULL, 0, 0}, xp = {NULL, 0, 0}, g = {NULL, 0, 0}, h = {NULL, 0, 0}, gg = {NULL, 0, 0}, q = {NULL, 0, 0};
  poly* stack = NULL;
  size_t top = 0, stack_cap = 0;
  int64_t* roots = NULL;
  size_t nroots = 0;
  bool ok = assign(&f, f_in, size);
  if (!ok) goto done;
  monic(&f, p);
  if (deg(&f) <= 0) goto done;

  {
    const int64_t x[2] = {0, 1};
    poly X = {(int64_t*)x, 2, 2};
    ok = powmod_poly(&X, (uint64_t)p, &f, p, &xp);
  }
  if (!ok) goto done;
  if (xp.n < 2) {
    ok = reserve(&xp, 2);
    if (!ok) goto done;
    for (size_t i = xp.n; i < 2; ++i) xp.c[i] = 0;
    xp.n = 2;
  }
  xp.c[1] = mod(xp.c[1] - 1, p);
  trim(&xp);
  ok = gcd(&f, &xp, p, &g);
  if (!ok || deg(&g) <= 0) goto done;

  roots = datamunge_alloc((size_t)deg(&g) * sizeof *roots);
  stack_cap = 16;
  stack = datamunge_calloc(stack_cap, sizeof *stack);
  ok = roots && stack;
  if (!ok) goto done;
  uint64_t s = seed ? seed : 0x9E3779B97F4A7C15ULL;
  stack[top++] = g;
  g.c = NULL;
  g.n = g.cap = 0;
  while (top > 0 && ok) {
    poly cur = stack[--top];
    const long d = deg(&cur);
    if (d <= 0) {
      poly_free(&cur);
      continue;
    }
    if (d == 1) {
      roots[nroots++] = mod(-cur.c[0], p);
      poly_free(&cur);
      continue;
    }
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    const int64_t delta = (int64_t)(s % (uint64_t)p);
    int64_t xd[2];
    xd[0] = delta;
    xd[1] = 1;
    poly XPD = {xd, 2, 2};
    ok = powmod_poly(&XPD, (uint64_t)((p - 1) / 2), &cur, p, &h);
    if (ok) {
      if (h.n != 0) h.c[0] = mod(h.c[0] - 1, p);
      trim(&h);
      ok = gcd(&cur, &h, p, &gg);
    }
    if (ok && deg(&gg) > 0 && deg(&gg) < d) ok = quotient(&cur, &gg, p, &q);
    if (ok && top + 2 > stack_cap) {
      poly* ns = datamunge_realloc(stack, 2 * stack_cap * sizeof *ns);
      if (ns) {
        stack = ns;
        stack_cap *= 2;
      } else {
        ok = false;
      }
    }
    if (!ok) {
      poly_free(&cur);
      break;
    }
    if (deg(&gg) > 0 && deg(&gg) < d) {
      stack[top++] = gg;
      stack[top++] = q;
      gg.c = q.c = NULL;
      gg.n = gg.cap = q.n = q.cap = 0;
      poly_free(&cur);
    } else {
      stack[top++] = cur;
    }
  }
  if (ok) qsort(roots, nroots, sizeof *roots, cmp_i64);

done:
  for (size_t i = 0; i < top; ++i) poly_free(&stack[i]);
  datamunge_free(stack);
  poly_free(&f);
  poly_free(&xp);
  poly_free(&g);
  poly_free(&h);
  poly_free(&gg);
  poly_free(&q);
  if (!ok) {
    datamunge_free(roots);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "berlekamp_roots: out of memory");
  }
  if (nroots == 0) {
    datamunge_free(roots);
    roots = NULL;
  }
  *roots_out = roots;
  *count = nroots;
  return DATAMUNGE_OK;
}
