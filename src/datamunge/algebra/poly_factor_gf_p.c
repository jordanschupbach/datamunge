/** @file poly_factor_gf_p.c
 *  @brief Polynomial arithmetic over GF(p), square-free decomposition and Berlekamp factoring. */
#include <datamunge/algebra/poly_factor_gf_p.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algebra_GfPoly Poly;
typedef datamunge_algebra_GfPolyList PolyList;

#define GF_MOD datamunge_algebra_gf_mod

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static datamunge_status zero_p(void) { return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "p must be nonzero"); }

static const Poly empty_poly = {NULL, 0};

/* ---- polynomial storage ------------------------------------------------------------------- */

/* A zero-filled polynomial of n coefficients (storage for at least one, so trimming an empty
   polynomial can store the constant 0). */
static datamunge_status poly_zeros(Poly* out, size_t n) {
  out->coeffs = (long long*)datamunge_calloc(n ? n : 1, sizeof(long long));
  out->size = n;
  return out->coeffs ? DATAMUNGE_OK : no_memory();
}

static datamunge_status poly_copy(Poly* out, const long long* a, size_t n) {
  DATAMUNGE_TRY(poly_zeros(out, n));
  if (n) memcpy(out->coeffs, a, n * sizeof(long long));
  return DATAMUNGE_OK;
}

static void poly_trim(Poly* a) {
  while (a->size > 1 && a->coeffs[a->size - 1] == 0) --a->size;
  if (a->size == 0) {
    a->coeffs[0] = 0;
    a->size = 1;
  }
}

static datamunge_status poly_trimmed(Poly* out, const long long* a, size_t n) {
  DATAMUNGE_TRY(poly_copy(out, a, n));
  poly_trim(out);
  return DATAMUNGE_OK;
}

static datamunge_status poly_constant(Poly* out, long long c) {
  DATAMUNGE_TRY(poly_zeros(out, 1));
  out->coeffs[0] = c;
  return DATAMUNGE_OK;
}

static void poly_release(Poly* a) {
  datamunge_free(a->coeffs);
  *a = empty_poly;
}

/* Moves *from into *to, releasing what *to held. */
static void poly_move(Poly* to, Poly* from) {
  datamunge_free(to->coeffs);
  *to = *from;
  *from = empty_poly;
}

static int poly_degree(const Poly* a) { return datamunge_algebra_gf_degree(a->size); }

static int poly_is_zero(const Poly* a) { return datamunge_algebra_gf_is_zero(a->coeffs, a->size); }

/* ---- polynomial lists --------------------------------------------------------------------- */

typedef struct {
  PolyList list;
  size_t capacity;
} ListBuilder;

/* Appends *poly (ownership moves in; *poly is left empty), with multiplicity m when the list
   carries multiplicities. */
static datamunge_status list_push(ListBuilder* b, Poly* poly, int with_multiplicity, int m) {
  if (b->list.count == b->capacity) {
    const size_t capacity = b->capacity ? 2 * b->capacity : 4;
    Poly* polys = (Poly*)datamunge_realloc(b->list.polys, capacity * sizeof(Poly));
    if (!polys) return no_memory();
    b->list.polys = polys;
    if (with_multiplicity) {
      int* ms = (int*)datamunge_realloc(b->list.multiplicities, capacity * sizeof(int));
      if (!ms) return no_memory();
      b->list.multiplicities = ms;
    }
    b->capacity = capacity;
  }
  b->list.polys[b->list.count] = *poly;
  if (with_multiplicity) b->list.multiplicities[b->list.count] = m;
  ++b->list.count;
  *poly = empty_poly;
  return DATAMUNGE_OK;
}

void datamunge_algebra_GfPoly_free(datamunge_algebra_GfPoly* poly) {
  if (!poly) return;
  poly_release(poly);
}

void datamunge_algebra_GfPolyList_free(datamunge_algebra_GfPolyList* list) {
  if (!list) return;
  for (size_t i = 0; i < list->count; ++i) datamunge_free(list->polys[i].coeffs);
  datamunge_free(list->polys);
  datamunge_free(list->multiplicities);
  list->polys = NULL;
  list->multiplicities = NULL;
  list->count = 0;
}

void datamunge_algebra_GfFactorization_free(datamunge_algebra_GfFactorization* factorization) {
  if (!factorization) return;
  datamunge_algebra_GfPolyList_free(&factorization->factors);
  factorization->leading = 0;
}

/* ---- arithmetic --------------------------------------------------------------------------- */

datamunge_status datamunge_algebra_gf_trim(const long long* a, size_t size, datamunge_algebra_GfPoly* out) {
  *out = empty_poly;
  return poly_trimmed(out, a, size);
}

datamunge_status datamunge_algebra_gf_mod_inverse(long long a, long long p, long long* out) {
  if (p == 0) return zero_p();
  long long r0 = p, r1 = GF_MOD(a, p), s0 = 0, s1 = 1;
  while (r1 != 0) {
    const long long q = r0 / r1;
    const long long r2 = r0 - q * r1;
    r0 = r1;
    r1 = r2;
    const long long s2 = s0 - q * s1;
    s0 = s1;
    s1 = s2;
  }
  if (r0 != 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "no inverse mod p (p is not prime, or the value is a multiple of p)");
  *out = GF_MOD(s0, p);
  return DATAMUNGE_OK;
}

/* Quotient (optional) and remainder of a / b; on failure nothing is left allocated. */
static datamunge_status divmod(const long long* a_in, size_t a_size, const long long* b_in, size_t b_size, long long p,
                               Poly* quotient, Poly* remainder) {
  Poly a = empty_poly, b = empty_poly, q = empty_poly;
  datamunge_status s = poly_trimmed(&a, a_in, a_size);
  if (s == DATAMUNGE_OK) s = poly_trimmed(&b, b_in, b_size);
  if (s != DATAMUNGE_OK) goto fail;
  if (poly_is_zero(&b)) {
    s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "division by the zero polynomial");
    goto fail;
  }
  const int da = poly_degree(&a);
  const int db = poly_degree(&b);
  if (da < db) {
    if (quotient && (s = poly_constant(quotient, 0)) != DATAMUNGE_OK) goto fail;
    poly_release(&b);
    *remainder = a;
    return DATAMUNGE_OK;
  }
  if (p == 0) {
    s = zero_p();
    goto fail;
  }

  if ((s = poly_zeros(&q, (size_t)(da - db + 1))) != DATAMUNGE_OK) goto fail;
  long long lead_inv;
  if ((s = datamunge_algebra_gf_mod_inverse(b.coeffs[(size_t)db], p, &lead_inv)) != DATAMUNGE_OK) goto fail;
  for (int k = da - db; k >= 0; --k) {
    const size_t sk = (size_t)k;
    const long long coef = GF_MOD(a.coeffs[sk + (size_t)db] * lead_inv, p);
    q.coeffs[sk] = coef;
    for (int j = 0; j <= db; ++j) {
      const size_t idx = sk + (size_t)j;
      a.coeffs[idx] = GF_MOD(a.coeffs[idx] - coef * b.coeffs[(size_t)j], p);
    }
  }
  poly_release(&b);
  poly_trim(&q);
  poly_trim(&a);
  if (quotient)
    *quotient = q;
  else
    poly_release(&q);
  *remainder = a;
  return DATAMUNGE_OK;

fail:
  poly_release(&a);
  poly_release(&b);
  poly_release(&q);
  return s;
}

datamunge_status datamunge_algebra_gf_divmod(const long long* a, size_t a_size, const long long* divisor,
                                             size_t divisor_size, long long p, datamunge_algebra_GfPoly* quotient,
                                             datamunge_algebra_GfPoly* remainder) {
  *quotient = empty_poly;
  *remainder = empty_poly;
  return divmod(a, a_size, divisor, divisor_size, p, quotient, remainder);
}

/* Quotient only. */
static datamunge_status divq(const Poly* a, const Poly* b, long long p, Poly* out) {
  Poly r = empty_poly;
  DATAMUNGE_TRY(divmod(a->coeffs, a->size, b->coeffs, b->size, p, out, &r));
  poly_release(&r);
  return DATAMUNGE_OK;
}

static datamunge_status gcd(const long long* a_in, size_t a_size, const long long* b_in, size_t b_size, long long p,
                            Poly* out) {
  Poly a = empty_poly, b = empty_poly, r = empty_poly;
  datamunge_status s = poly_trimmed(&a, a_in, a_size);
  if (s == DATAMUNGE_OK) s = poly_trimmed(&b, b_in, b_size);
  if (s != DATAMUNGE_OK) goto fail;
  while (!poly_is_zero(&b)) {
    if ((s = divmod(a.coeffs, a.size, b.coeffs, b.size, p, NULL, &r)) != DATAMUNGE_OK) goto fail;
    poly_move(&a, &b);
    poly_move(&b, &r);
  }
  if (!poly_is_zero(&a)) {
    long long inv;
    if ((s = datamunge_algebra_gf_mod_inverse(a.coeffs[a.size - 1], p, &inv)) != DATAMUNGE_OK) goto fail;
    for (size_t i = 0; i < a.size; ++i) a.coeffs[i] = GF_MOD(a.coeffs[i] * inv, p);
  }
  poly_release(&b);
  *out = a;
  return DATAMUNGE_OK;

fail:
  poly_release(&a);
  poly_release(&b);
  poly_release(&r);
  return s;
}

datamunge_status datamunge_algebra_gf_gcd(const long long* a, size_t a_size, const long long* b, size_t b_size,
                                          long long p, datamunge_algebra_GfPoly* out) {
  *out = empty_poly;
  return gcd(a, a_size, b, b_size, p, out);
}

static datamunge_status mul_x_mod(const long long* poly, size_t poly_size, const long long* modulus,
                                  size_t modulus_size, long long p, Poly* out) {
  Poly shifted = empty_poly;
  DATAMUNGE_TRY(poly_zeros(&shifted, poly_size + 1));
  for (size_t k = 0; k < poly_size; ++k) shifted.coeffs[k + 1] = poly[k];
  const datamunge_status s = divmod(shifted.coeffs, shifted.size, modulus, modulus_size, p, NULL, out);
  poly_release(&shifted);
  return s;
}

datamunge_status datamunge_algebra_gf_mul_x_mod(const long long* poly, size_t poly_size, const long long* modulus,
                                                size_t modulus_size, long long p, datamunge_algebra_GfPoly* out) {
  *out = empty_poly;
  return mul_x_mod(poly, poly_size, modulus, modulus_size, p, out);
}

datamunge_status datamunge_algebra_gf_mul(const long long* a, size_t a_size, const long long* b, size_t b_size,
                                          long long p, datamunge_algebra_GfPoly* out) {
  *out = empty_poly;
  if (datamunge_algebra_gf_is_zero(a, a_size) || datamunge_algebra_gf_is_zero(b, b_size)) return poly_constant(out, 0);
  const size_t n = a_size + b_size - 1;
  if (n > PTRDIFF_MAX / sizeof(long long))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  DATAMUNGE_TRY(poly_zeros(out, n));
  for (size_t i = 0; i < a_size; ++i)
    if (a[i] != 0) {
      if (p == 0 && b_size > 0) {
        poly_release(out);
        return zero_p();
      }
      for (size_t j = 0; j < b_size; ++j) out->coeffs[i + j] = GF_MOD(out->coeffs[i + j] + a[i] * b[j], p);
    }
  poly_trim(out);
  return DATAMUNGE_OK;
}

static datamunge_status derivative(const long long* a, size_t size, long long p, Poly* out) {
  if (size <= 1) return poly_constant(out, 0);
  if (p == 0) return zero_p();
  DATAMUNGE_TRY(poly_zeros(out, size - 1));
  for (size_t i = 1; i < size; ++i) out->coeffs[i - 1] = GF_MOD(a[i] * (long long)(i % (size_t)p), p);
  poly_trim(out);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algebra_gf_derivative(const long long* a, size_t size, long long p,
                                                 datamunge_algebra_GfPoly* out) {
  *out = empty_poly;
  return derivative(a, size, p, out);
}

/* ---- square-free decomposition ------------------------------------------------------------ */

static datamunge_status square_free(const Poly* f, long long p, ListBuilder* out);

/* c = h(x^p), and a^(1/p) = a in GF(p), so c^(1/p) = h(x): append the parts of h with their
   multiplicities scaled by p. */
static datamunge_status pth_root_parts(const Poly* c, long long p, ListBuilder* out) {
  size_t count = 0;
  for (size_t i = 0; i < c->size; i += (size_t)p) ++count;
  Poly h = empty_poly;
  DATAMUNGE_TRY(poly_zeros(&h, count));
  count = 0;
  for (size_t i = 0; i < c->size; i += (size_t)p) h.coeffs[count++] = c->coeffs[i];
  poly_trim(&h);
  if (p == 1 && poly_degree(&h) > 0) {
    /* Over "GF(1)" every derivative vanishes and the p-th root of h is h: no termination. */
    poly_release(&h);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "p must not be 1");
  }
  ListBuilder inner = {{NULL, NULL, 0}, 0};
  datamunge_status s = square_free(&h, p, &inner);
  poly_release(&h);
  for (size_t i = 0; s == DATAMUNGE_OK && i < inner.list.count; ++i)
    s = list_push(out, &inner.list.polys[i], 1, inner.list.multiplicities[i] * (int)p);
  datamunge_algebra_GfPolyList_free(&inner.list);
  return s;
}

static datamunge_status square_free(const Poly* f, long long p, ListBuilder* out) {
  if (poly_degree(f) <= 0) return DATAMUNGE_OK;
  Poly fp = empty_poly, c = empty_poly, w = empty_poly, y = empty_poly, z = empty_poly, t = empty_poly;
  datamunge_status s = derivative(f->coeffs, f->size, p, &fp);
  if (s != DATAMUNGE_OK) goto done;
  if (poly_is_zero(&fp)) {
    s = pth_root_parts(f, p, out);
    goto done;
  }
  if ((s = gcd(f->coeffs, f->size, fp.coeffs, fp.size, p, &c)) != DATAMUNGE_OK) goto done;
  if ((s = divq(f, &c, p, &w)) != DATAMUNGE_OK) goto done;
  for (int i = 1; poly_degree(&w) > 0; ++i) {
    if ((s = gcd(w.coeffs, w.size, c.coeffs, c.size, p, &y)) != DATAMUNGE_OK) goto done;
    if ((s = divq(&w, &y, p, &z)) != DATAMUNGE_OK) goto done;
    if (poly_degree(&z) > 0) {
      if ((s = list_push(out, &z, 1, i)) != DATAMUNGE_OK) goto done;
    } else {
      poly_release(&z);
    }
    poly_move(&w, &y);
    if ((s = divq(&c, &w, p, &t)) != DATAMUNGE_OK) goto done;
    poly_move(&c, &t);
  }
  if (poly_degree(&c) > 0) s = pth_root_parts(&c, p, out);

done:
  poly_release(&fp);
  poly_release(&c);
  poly_release(&w);
  poly_release(&y);
  poly_release(&z);
  poly_release(&t);
  return s;
}

datamunge_status datamunge_algebra_gf_square_free(const long long* f, size_t size, long long p,
                                                  datamunge_algebra_GfPolyList* out) {
  ListBuilder b = {{NULL, NULL, 0}, 0};
  const Poly fv = {(long long*)f, size};
  const datamunge_status s = square_free(&fv, p, &b);
  if (s != DATAMUNGE_OK) datamunge_algebra_GfPolyList_free(&b.list);
  *out = b.list;
  return s;
}

/* ---- Berlekamp ---------------------------------------------------------------------------- */

static datamunge_status null_space(const Poly* f, long long p, ListBuilder* out) {
  const int n = poly_degree(f);
  const size_t un = n > 0 ? (size_t)n : 0;
  long long* Q = NULL;
  long long* M = NULL;
  int* pivot_col = NULL;
  unsigned char* is_pivot_col = NULL;
  Poly current = empty_poly, next = empty_poly, v = empty_poly;
  datamunge_status s = DATAMUNGE_OK;
  if (n < 0) /* an empty input: the C++ original sized its matrix with (size_t)-1 */
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  if (un == 0) return DATAMUNGE_OK;

  Q = (long long*)datamunge_calloc(un * un, sizeof(long long));
  M = (long long*)datamunge_calloc(un * un, sizeof(long long));
  pivot_col = (int*)datamunge_calloc(un, sizeof(int));
  is_pivot_col = (unsigned char*)datamunge_calloc(un, 1);
  if (!Q || !M || !pivot_col || !is_pivot_col) {
    s = no_memory();
    goto done;
  }

  /* Q[i] = coefficients of x^(i*p) mod f, as a length-n row (padded/truncated to degree < n). */
  if ((s = poly_constant(&current, 1)) != DATAMUNGE_OK) goto done;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= poly_degree(&current) && j < n; ++j) Q[(size_t)i * un + (size_t)j] = current.coeffs[j];
    if ((s = poly_copy(&next, current.coeffs, current.size)) != DATAMUNGE_OK) goto done;
    for (long long step = 0; step < p; ++step) {
      Poly t = empty_poly;
      if ((s = mul_x_mod(next.coeffs, next.size, f->coeffs, f->size, p, &t)) != DATAMUNGE_OK) goto done;
      poly_move(&next, &t);
    }
    poly_move(&current, &next);
  }

  /* v^p = v means v^T (Q - I) = 0: the null space of M = (Q - I)^T. */
  if (p == 0) {
    s = zero_p();
    goto done;
  }
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      M[(size_t)j * un + (size_t)i] = GF_MOD(Q[(size_t)i * un + (size_t)j] - (i == j ? 1 : 0), p);

  /* Gaussian elimination to row-reduced echelon form, tracking pivot columns. */
  for (size_t r = 0; r < un; ++r) pivot_col[r] = -1;
  int rank = 0;
  for (int col = 0; col < n && rank < n; ++col) {
    int pivot_row = -1;
    for (int row = rank; row < n; ++row) {
      if (M[(size_t)row * un + (size_t)col] != 0) {
        pivot_row = row;
        break;
      }
    }
    if (pivot_row < 0) continue;
    if (pivot_row != rank) {
      long long* pr = M + (size_t)pivot_row * un;
      long long* rr = M + (size_t)rank * un;
      for (size_t k = 0; k < un; ++k) {
        const long long tmp = pr[k];
        pr[k] = rr[k];
        rr[k] = tmp;
      }
    }

    long long* rank_row = M + (size_t)rank * un;
    long long inv;
    if ((s = datamunge_algebra_gf_mod_inverse(rank_row[col], p, &inv)) != DATAMUNGE_OK) goto done;
    for (size_t k = 0; k < un; ++k) rank_row[k] = GF_MOD(rank_row[k] * inv, p);

    for (int row = 0; row < n; ++row) {
      if (row == rank) continue;
      long long* rrow = M + (size_t)row * un;
      const long long factor = rrow[col];
      if (factor == 0) continue;
      for (size_t k = 0; k < un; ++k) rrow[k] = GF_MOD(rrow[k] - factor * rank_row[k], p);
    }
    pivot_col[rank] = col;
    ++rank;
  }

  for (int r = 0; r < rank; ++r) is_pivot_col[pivot_col[r]] = 1;

  for (int free_col = 0; free_col < n; ++free_col) {
    if (is_pivot_col[free_col]) continue;
    if ((s = poly_zeros(&v, un)) != DATAMUNGE_OK) goto done;
    v.coeffs[free_col] = 1;
    for (int r = 0; r < rank; ++r) v.coeffs[pivot_col[r]] = GF_MOD(-M[(size_t)r * un + (size_t)free_col], p);
    poly_trim(&v);
    if ((s = list_push(out, &v, 0, 0)) != DATAMUNGE_OK) goto done;
  }

done:
  datamunge_free(Q);
  datamunge_free(M);
  datamunge_free(pivot_col);
  datamunge_free(is_pivot_col);
  poly_release(&current);
  poly_release(&next);
  poly_release(&v);
  return s;
}

datamunge_status datamunge_algebra_berlekamp_null_space(const long long* f, size_t size, long long p,
                                                        datamunge_algebra_GfPolyList* out) {
  ListBuilder b = {{NULL, NULL, 0}, 0};
  const Poly fv = {(long long*)f, size};
  const datamunge_status s = null_space(&fv, p, &b);
  if (s != DATAMUNGE_OK) datamunge_algebra_GfPolyList_free(&b.list);
  *out = b.list;
  return s;
}

/* Trims, reduces mod p and trims again (the common prologue of the public entry points). */
static datamunge_status reduce_input(const long long* poly, size_t size, long long p, Poly* f) {
  DATAMUNGE_TRY(poly_trimmed(f, poly, size));
  if (p == 0) {
    poly_release(f);
    return zero_p();
  }
  for (size_t i = 0; i < f->size; ++i) f->coeffs[i] = GF_MOD(f->coeffs[i], p);
  poly_trim(f);
  return DATAMUNGE_OK;
}

static datamunge_status make_monic(Poly* f, long long p) {
  long long inv;
  DATAMUNGE_TRY(datamunge_algebra_gf_mod_inverse(f->coeffs[f->size - 1], p, &inv));
  for (size_t i = 0; i < f->size; ++i) f->coeffs[i] = GF_MOD(f->coeffs[i] * inv, p);
  return DATAMUNGE_OK;
}

/* Berlekamp factoring of an already reduced, trimmed polynomial (consumes nothing). */
static datamunge_status berlekamp(const Poly* f_in, long long p, ListBuilder* result) {
  Poly f = empty_poly, remaining = empty_poly, shifted = empty_poly, g = empty_poly, t = empty_poly;
  ListBuilder basis = {{NULL, NULL, 0}, 0}, factors = {{NULL, NULL, 0}, 0}, refined = {{NULL, NULL, 0}, 0},
              pieces = {{NULL, NULL, 0}, 0};
  datamunge_status s = poly_copy(&f, f_in->coeffs, f_in->size);
  if (s != DATAMUNGE_OK) goto done;
  if (poly_degree(&f) <= 0) {
    s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "poly must have degree >= 1");
    goto done;
  }

  /* Normalize to monic. */
  if (f.coeffs[f.size - 1] != 1 && (s = make_monic(&f, p)) != DATAMUNGE_OK) goto done;

  if ((s = null_space(&f, p, &basis)) != DATAMUNGE_OK) goto done;
  const size_t nullity = basis.list.count; /* number of distinct irreducible factors */

  /* Split f by successive basis vectors: for each nontrivial null-space vector v, refine every
     current factor via gcd(factor, v - c) for c in 0..p-1. */
  if ((s = list_push(&factors, &f, 0, 0)) != DATAMUNGE_OK) goto done;
  for (size_t b = 0; b < basis.list.count; ++b) {
    if ((int)factors.list.count >= (int)nullity) break;
    const Poly* v = &basis.list.polys[b];
    for (size_t fi = 0; fi < factors.list.count; ++fi) {
      Poly* factor = &factors.list.polys[fi];
      if (poly_degree(factor) <= 1) {
        if ((s = list_push(&refined, factor, 0, 0)) != DATAMUNGE_OK) goto done;
        continue;
      }
      if ((s = poly_copy(&remaining, factor->coeffs, factor->size)) != DATAMUNGE_OK) goto done;
      for (long long c = 0; c < p && poly_degree(&remaining) > 0; ++c) {
        if ((s = poly_trimmed(&shifted, v->coeffs, v->size)) != DATAMUNGE_OK) goto done;
        shifted.coeffs[0] = GF_MOD(shifted.coeffs[0] - c, p);
        s = gcd(remaining.coeffs, remaining.size, shifted.coeffs, shifted.size, p, &g);
        poly_release(&shifted);
        if (s != DATAMUNGE_OK) goto done;
        if (poly_degree(&g) > 0) {
          if ((s = divq(&remaining, &g, p, &t)) != DATAMUNGE_OK) goto done;
          if ((s = list_push(&pieces, &g, 0, 0)) != DATAMUNGE_OK) goto done;
          poly_move(&remaining, &t);
        } else {
          poly_release(&g);
        }
      }
      if (poly_degree(&remaining) > 0) {
        if ((s = list_push(&pieces, &remaining, 0, 0)) != DATAMUNGE_OK) goto done;
      } else {
        poly_release(&remaining);
      }
      if (pieces.list.count == 0) {
        if ((s = list_push(&refined, factor, 0, 0)) != DATAMUNGE_OK) goto done;
      } else {
        for (size_t k = 0; k < pieces.list.count; ++k)
          if ((s = list_push(&refined, &pieces.list.polys[k], 0, 0)) != DATAMUNGE_OK) goto done;
        pieces.list.count = 0;
      }
    }
    datamunge_algebra_GfPolyList_free(&factors.list);
    factors = refined;
    refined.list.polys = NULL;
    refined.list.multiplicities = NULL;
    refined.list.count = 0;
    refined.capacity = 0;
  }

  for (size_t k = 0; k < factors.list.count; ++k)
    if ((s = list_push(result, &factors.list.polys[k], 0, 0)) != DATAMUNGE_OK) goto done;

done:
  poly_release(&f);
  poly_release(&remaining);
  poly_release(&shifted);
  poly_release(&g);
  poly_release(&t);
  datamunge_algebra_GfPolyList_free(&basis.list);
  datamunge_algebra_GfPolyList_free(&factors.list);
  datamunge_algebra_GfPolyList_free(&refined.list);
  datamunge_algebra_GfPolyList_free(&pieces.list);
  return s;
}

/* berlekamp_factor(): reduce the input mod p, then factor it, appending to *out. */
static datamunge_status berlekamp_factor_list(const long long* poly, size_t size, long long p, ListBuilder* out) {
  Poly f = empty_poly;
  datamunge_status s = reduce_input(poly, size, p, &f);
  if (s == DATAMUNGE_OK) s = berlekamp(&f, p, out);
  poly_release(&f);
  return s;
}

datamunge_status datamunge_algebra_berlekamp_factor(const long long* poly, size_t size, long long p,
                                                    datamunge_algebra_GfPolyList* out) {
  ListBuilder b = {{NULL, NULL, 0}, 0};
  const datamunge_status s = berlekamp_factor_list(poly, size, p, &b);
  if (s != DATAMUNGE_OK) datamunge_algebra_GfPolyList_free(&b.list);
  *out = b.list;
  return s;
}

datamunge_status datamunge_algebra_berlekamp_factor_count(const long long* poly, size_t size, long long p, int* out) {
  Poly f = empty_poly;
  ListBuilder basis = {{NULL, NULL, 0}, 0};
  datamunge_status s = reduce_input(poly, size, p, &f);
  if (s != DATAMUNGE_OK) return s;
  if (poly_degree(&f) <= 0)
    s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "berlekamp_factor_count: degree must be >= 1");
  if (s == DATAMUNGE_OK) s = make_monic(&f, p);
  if (s == DATAMUNGE_OK) s = null_space(&f, p, &basis);
  if (s == DATAMUNGE_OK) *out = (int)basis.list.count;
  poly_release(&f);
  datamunge_algebra_GfPolyList_free(&basis.list);
  return s;
}

/* Factor order: by size, then lexicographically by coefficients. */
static int factor_less(const Poly* a, const Poly* b) {
  if (a->size != b->size) return a->size < b->size;
  for (size_t i = 0; i < a->size; ++i)
    if (a->coeffs[i] != b->coeffs[i]) return a->coeffs[i] < b->coeffs[i];
  return 0;
}

/* Stable merge sort of polys[lo, hi) with their multiplicities. */
static void merge_sort(Poly* polys, int* ms, Poly* tp, int* tm, size_t lo, size_t hi) {
  if (hi - lo < 2) return;
  const size_t mid = lo + (hi - lo) / 2;
  merge_sort(polys, ms, tp, tm, lo, mid);
  merge_sort(polys, ms, tp, tm, mid, hi);
  size_t i = lo, j = mid, k = lo;
  while (i < mid && j < hi) {
    if (factor_less(&polys[j], &polys[i])) {
      tp[k] = polys[j];
      tm[k++] = ms[j++];
    } else {
      tp[k] = polys[i];
      tm[k++] = ms[i++];
    }
  }
  while (i < mid) {
    tp[k] = polys[i];
    tm[k++] = ms[i++];
  }
  while (j < hi) {
    tp[k] = polys[j];
    tm[k++] = ms[j++];
  }
  for (k = lo; k < hi; ++k) {
    polys[k] = tp[k];
    ms[k] = tm[k];
  }
}

datamunge_status datamunge_algebra_factor_gf_p(const long long* poly, size_t size, long long p,
                                               datamunge_algebra_GfFactorization* out) {
  Poly f = empty_poly;
  ListBuilder parts = {{NULL, NULL, 0}, 0}, found = {{NULL, NULL, 0}, 0}, pieces = {{NULL, NULL, 0}, 0};
  Poly* tp = NULL;
  int* tm = NULL;
  out->leading = 0;
  out->factors.polys = NULL;
  out->factors.multiplicities = NULL;
  out->factors.count = 0;
  datamunge_status s = reduce_input(poly, size, p, &f);
  if (s != DATAMUNGE_OK) return s;
  if (poly_is_zero(&f)) {
    s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "factor_gf_p: zero polynomial");
    goto done;
  }
  const long long leading = f.coeffs[f.size - 1];
  if ((s = make_monic(&f, p)) != DATAMUNGE_OK) goto done;
  if ((s = square_free(&f, p, &parts)) != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < parts.list.count; ++i) {
    if ((s = berlekamp_factor_list(parts.list.polys[i].coeffs, parts.list.polys[i].size, p, &pieces)) != DATAMUNGE_OK)
      goto done;
    for (size_t k = 0; k < pieces.list.count; ++k)
      if ((s = list_push(&found, &pieces.list.polys[k], 1, parts.list.multiplicities[i])) != DATAMUNGE_OK) goto done;
    datamunge_algebra_GfPolyList_free(&pieces.list);
    pieces.capacity = 0;
  }
  if (found.list.count > 1) {
    tp = (Poly*)datamunge_calloc(found.list.count, sizeof(Poly));
    tm = (int*)datamunge_calloc(found.list.count, sizeof(int));
    if (!tp || !tm) {
      s = no_memory();
      goto done;
    }
    merge_sort(found.list.polys, found.list.multiplicities, tp, tm, 0, found.list.count);
  }
  out->leading = leading;
  out->factors = found.list;
  found.list.polys = NULL;
  found.list.multiplicities = NULL;
  found.list.count = 0;

done:
  poly_release(&f);
  datamunge_free(tp);
  datamunge_free(tm);
  datamunge_algebra_GfPolyList_free(&parts.list);
  datamunge_algebra_GfPolyList_free(&found.list);
  datamunge_algebra_GfPolyList_free(&pieces.list);
  return s;
}

/* ---- counting ----------------------------------------------------------------------------- */

static int mobius(int m) {
  int sign = 1;
  for (int q = 2; q * q <= m; ++q)
    if (m % q == 0) {
      m /= q;
      if (m % q == 0) return 0;
      sign = -sign;
    }
  return m > 1 ? -sign : sign;
}

static double count_irreducibles(long long p, int d) {
  double total = 0.0;
  for (int e = 1; e <= d; ++e)
    if (d % e == 0) total += mobius(d / e) * pow((double)p, (double)e);
  return total / d;
}

datamunge_status datamunge_algebra_count_monic_irreducibles(long long p, int d, double* out) {
  if (d < 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "count_monic_irreducibles: degree must be >= 1");
  *out = count_irreducibles(p, d);
  return DATAMUNGE_OK;
}

double datamunge_algebra_expected_distinct_irreducible_factors(long long p, int n) {
  double total = 0.0;
  for (int d = 1; d <= n; ++d) total += count_irreducibles(p, d) / pow((double)p, (double)d);
  return total;
}
