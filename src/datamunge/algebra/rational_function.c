/** @file rational_function.c
 *  @brief Reduced rational functions over double coefficients.
 */
#include <datamunge/algebra/rational_function.h>

#include <datamunge/algebra/poly_gcd.h>
#include <datamunge/algebra/polynomial.h>
#include <datamunge/base/alloc.h>

#include <string.h>

void datamunge_algebra_RationalFunction_clear(datamunge_algebra_RationalFunction* f) {
  if (!f) return;
  datamunge_free(f->numerator);
  datamunge_free(f->denominator);
  memset(f, 0, sizeof *f);
}

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/* Trimmed copy into a fresh buffer of capacity max(n, 1); empty input is {0}. */
static double* trimmed_copy(const double* c, size_t n, size_t* len) {
  double* p = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  if (!p) return NULL;
  if (n == 0) {
    p[0] = 0.0;
    *len = 1;
    return p;
  }
  memcpy(p, c, n * sizeof(double));
  *len = datamunge_algebra_polynomial_trim(p, n);
  return p;
}

/* Builds the reduced function from owned trimmed arrays (always consumes them). */
static datamunge_status build(double* num, size_t nn, double* den, size_t nd,
                              datamunge_algebra_RationalFunction* out) {
  double *g = NULL, *q = NULL, *r = NULL;
  size_t ng, nq, nr, cap;
  double lead;
  datamunge_status st = DATAMUNGE_OK;
  if (datamunge_algebra_polynomial_is_zero(den, nd)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "denominator must be nonzero");
    goto done;
  }
  cap = nn < nd ? nd : nn;
  g = (double*)datamunge_alloc(cap * sizeof(double));
  q = (double*)datamunge_alloc(cap * sizeof(double));
  r = (double*)datamunge_alloc(cap * sizeof(double));
  if (!g || !q || !r) {
    st = oom();
    goto done;
  }
  st = datamunge_algebra_poly_gcd(num, nn, den, nd, g, &ng);
  if (st != DATAMUNGE_OK) goto done;
  if ((int)ng - 1 > 0) {
    st = datamunge_algebra_polynomial_divmod(num, nn, g, ng, q, &nq, r, &nr);
    if (st != DATAMUNGE_OK) goto done;
    memcpy(num, q, nq * sizeof(double));
    nn = nq;
    st = datamunge_algebra_polynomial_divmod(den, nd, g, ng, q, &nq, r, &nr);
    if (st != DATAMUNGE_OK) goto done;
    memcpy(den, q, nq * sizeof(double));
    nd = nq;
  }
  lead = den[nd - 1];
  if (lead != 1.0) {
    nn = datamunge_algebra_polynomial_scale(num, nn, 1.0 / lead, num);
    nd = datamunge_algebra_polynomial_scale(den, nd, 1.0 / lead, den);
  }
  out->numerator = num;
  out->numerator_size = nn;
  out->denominator = den;
  out->denominator_size = nd;
  num = den = NULL;
done:
  datamunge_free(num);
  datamunge_free(den);
  datamunge_free(g);
  datamunge_free(q);
  datamunge_free(r);
  return st;
}

datamunge_status datamunge_algebra_RationalFunction_create(const double* num, size_t nn, const double* den, size_t nd,
                                                          datamunge_algebra_RationalFunction* out) {
  size_t ln = 0, ld = 0;
  double* n = trimmed_copy(num, nn, &ln);
  double* d = trimmed_copy(den, nd, &ld);
  if (!n || !d) {
    datamunge_free(n);
    datamunge_free(d);
    return oom();
  }
  return build(n, ln, d, ld, out);
}

datamunge_status datamunge_algebra_RationalFunction_evaluate(const datamunge_algebra_RationalFunction* f, double x,
                                                            double* out) {
  const double d = datamunge_algebra_polynomial_evaluate(f->denominator, f->denominator_size, x);
  if (d == 0.0) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "rational function has a pole at x");
  *out = datamunge_algebra_polynomial_evaluate(f->numerator, f->numerator_size, x) / d;
  return DATAMUNGE_OK;
}

/* Product a * b into a fresh trimmed buffer. */
static double* product(const double* a, size_t na, const double* b, size_t nb, size_t* len) {
  const size_t cap = (na ? na : 1) + (nb ? nb : 1) - 1;
  double* p = (double*)datamunge_alloc(cap * sizeof(double));
  if (p) *len = datamunge_algebra_polynomial_multiply(a, na, b, nb, p);
  return p;
}

/* (a.num b.den +- b.num a.den) / (a.den b.den). */
static datamunge_status add_impl(const datamunge_algebra_RationalFunction* a,
                                 const datamunge_algebra_RationalFunction* b, int subtract,
                                 datamunge_algebra_RationalFunction* out) {
  size_t l1 = 0, l2 = 0, ln = 0, ld = 0;
  double* t1 = product(a->numerator, a->numerator_size, b->denominator, b->denominator_size, &l1);
  double* t2 = product(b->numerator, b->numerator_size, a->denominator, a->denominator_size, &l2);
  double *num = NULL, *den = NULL;
  if (t1 && t2) {
    num = (double*)datamunge_alloc((l1 < l2 ? l2 : l1) * sizeof(double));
    if (num) ln = datamunge_algebra_polynomial_add(t1, l1, t2, l2, subtract != 0, num);
  }
  datamunge_free(t1);
  datamunge_free(t2);
  if (num) den = product(a->denominator, a->denominator_size, b->denominator, b->denominator_size, &ld);
  if (!num || !den) {
    datamunge_free(num);
    datamunge_free(den);
    return oom();
  }
  return build(num, ln, den, ld, out);
}

datamunge_status datamunge_algebra_RationalFunction_add(const datamunge_algebra_RationalFunction* a,
                                                       const datamunge_algebra_RationalFunction* b,
                                                       datamunge_algebra_RationalFunction* out) {
  return add_impl(a, b, 0, out);
}

datamunge_status datamunge_algebra_RationalFunction_subtract(const datamunge_algebra_RationalFunction* a,
                                                            const datamunge_algebra_RationalFunction* b,
                                                            datamunge_algebra_RationalFunction* out) {
  return add_impl(a, b, 1, out);
}

/* (n1 n2) / (d1 d2). */
static datamunge_status ratio(const double* n1, size_t ln1, const double* n2, size_t ln2, const double* d1,
                              size_t ld1, const double* d2, size_t ld2, datamunge_algebra_RationalFunction* out) {
  size_t ln = 0, ld = 0;
  double* num = product(n1, ln1, n2, ln2, &ln);
  double* den = num ? product(d1, ld1, d2, ld2, &ld) : NULL;
  if (!num || !den) {
    datamunge_free(num);
    datamunge_free(den);
    return oom();
  }
  return build(num, ln, den, ld, out);
}

datamunge_status datamunge_algebra_RationalFunction_multiply(const datamunge_algebra_RationalFunction* a,
                                                            const datamunge_algebra_RationalFunction* b,
                                                            datamunge_algebra_RationalFunction* out) {
  return ratio(a->numerator, a->numerator_size, b->numerator, b->numerator_size, a->denominator,
               a->denominator_size, b->denominator, b->denominator_size, out);
}

datamunge_status datamunge_algebra_RationalFunction_divide(const datamunge_algebra_RationalFunction* a,
                                                          const datamunge_algebra_RationalFunction* b,
                                                          datamunge_algebra_RationalFunction* out) {
  if (datamunge_algebra_polynomial_is_zero(b->numerator, b->numerator_size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "division by a zero rational function");
  return ratio(a->numerator, a->numerator_size, b->denominator, b->denominator_size, a->denominator,
               a->denominator_size, b->numerator, b->numerator_size, out);
}

datamunge_status datamunge_algebra_RationalFunction_to_string(const datamunge_algebra_RationalFunction* f,
                                                             char** out) {
  char *ns = NULL, *ds = NULL, *s;
  size_t a, b;
  datamunge_status st = datamunge_algebra_polynomial_to_string(f->numerator, f->numerator_size, &ns);
  if (st == DATAMUNGE_OK) st = datamunge_algebra_polynomial_to_string(f->denominator, f->denominator_size, &ds);
  if (st != DATAMUNGE_OK) {
    datamunge_free(ns);
    return st;
  }
  a = strlen(ns);
  b = strlen(ds);
  s = (char*)datamunge_alloc(a + b + 8);
  if (!s) {
    datamunge_free(ns);
    datamunge_free(ds);
    return oom();
  }
  s[0] = '(';
  memcpy(s + 1, ns, a);
  memcpy(s + 1 + a, ") / (", 5);
  memcpy(s + 6 + a, ds, b);
  s[6 + a + b] = ')';
  s[7 + a + b] = '\0';
  datamunge_free(ns);
  datamunge_free(ds);
  *out = s;
  return DATAMUNGE_OK;
}
