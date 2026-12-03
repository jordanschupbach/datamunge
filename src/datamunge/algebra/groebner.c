/** @file groebner.c
 *  @brief Buchberger's algorithm over the sparse multivariate polynomial C API.
 */
#include <datamunge/algebra/groebner.h>

#include <datamunge/base/alloc.h>

#include <stdbool.h>
#include <string.h>

typedef datamunge_algebra_MultivariatePolynomial Poly;

/** @brief Allocation failure.  @return DATAMUNGE_NO_MEMORY. */
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "groebner: out of memory"); }

/** @brief Arity mismatch.  @return DATAMUNGE_INVALID_ARGUMENT. */
static datamunge_status mismatch(void) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "polynomials must have the same number of variables");
}

/** @brief Deep copy.  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
static datamunge_status copy(const Poly* p, Poly* out) {
  return datamunge_algebra_multivariate_polynomial_from_terms(p->num_variables, p->exponents, p->coefficients,
                                                              p->num_terms, out);
}

/** @brief Replaces @p target by @p value (taking ownership).  @param target Old.  @param value New. */
static void replace(Poly* target, Poly* value) {
  datamunge_algebra_MultivariatePolynomial_free(target);
  *target = *value;
  memset(value, 0, sizeof *value);
}

/** @brief Single term polynomial coef * x^exp.  @return DATAMUNGE_OK or an error. */
static datamunge_status monomial(int n, const int* exp, double coef, Poly* out) {
  return datamunge_algebra_multivariate_polynomial_from_terms(n, exp, &coef, 1, out);
}

datamunge_status datamunge_algebra_groebner_s_polynomial(const Poly* f, const Poly* g,
                                                         datamunge_algebra_MonomialOrder order, Poly* out) {
  memset(out, 0, sizeof *out);
  size_t lfi = 0, lgi = 0;
  DATAMUNGE_TRY(datamunge_algebra_multivariate_polynomial_leading_term(f, order, &lfi));
  DATAMUNGE_TRY(datamunge_algebra_multivariate_polynomial_leading_term(g, order, &lgi));
  if (f->num_variables != g->num_variables) return mismatch();
  const int n = f->num_variables;
  const size_t w = (size_t)n;
  const int* lf = f->exponents + lfi * w;
  const int* lg = g->exponents + lgi * w;
  int* exp_f = (int*)datamunge_calloc(w ? w : 1, sizeof(int));
  int* exp_g = (int*)datamunge_calloc(w ? w : 1, sizeof(int));
  Poly mono_f = {0}, mono_g = {0}, ff = {0}, gg = {0};
  datamunge_status s = DATAMUNGE_OK;
  if (!exp_f || !exp_g) {
    s = no_memory();
    goto done;
  }
  for (size_t i = 0; i < w; ++i) {
    const int lcm = lf[i] < lg[i] ? lg[i] : lf[i];
    exp_f[i] = lcm - lf[i];
    exp_g[i] = lcm - lg[i];
  }
  if ((s = monomial(n, exp_f, 1.0 / f->coefficients[lfi], &mono_f)) != DATAMUNGE_OK) goto done;
  if ((s = monomial(n, exp_g, 1.0 / g->coefficients[lgi], &mono_g)) != DATAMUNGE_OK) goto done;
  if ((s = datamunge_algebra_multivariate_polynomial_multiply(f, &mono_f, &ff)) != DATAMUNGE_OK) goto done;
  if ((s = datamunge_algebra_multivariate_polynomial_multiply(g, &mono_g, &gg)) != DATAMUNGE_OK) goto done;
  s = datamunge_algebra_multivariate_polynomial_subtract(&ff, &gg, out);
done:
  datamunge_free(exp_f);
  datamunge_free(exp_g);
  datamunge_algebra_MultivariatePolynomial_free(&mono_f);
  datamunge_algebra_MultivariatePolynomial_free(&mono_g);
  datamunge_algebra_MultivariatePolynomial_free(&ff);
  datamunge_algebra_MultivariatePolynomial_free(&gg);
  return s;
}

/** @brief Whether every divisor exponent is at most the dividend's.  @return The test. */
static bool divides(const int* divisor, const int* dividend, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (divisor[i] > dividend[i]) return false;
  return true;
}

datamunge_status datamunge_algebra_multivariate_reduce(const Poly* p0, const Poly* basis, size_t count,
                                                       datamunge_algebra_MonomialOrder order, Poly* out) {
  memset(out, 0, sizeof *out);
  const int n = p0->num_variables;
  const size_t w = (size_t)(n < 0 ? 0 : n);
  if (p0->num_terms)
    for (size_t k = 0; k < count; ++k)
      if (basis[k].num_terms && basis[k].num_variables != n) return mismatch();
  Poly p = {0}, remainder = {0}, term = {0}, product = {0}, next = {0};
  int* exp = (int*)datamunge_calloc(w ? w : 1, sizeof(int));
  datamunge_status s = exp ? DATAMUNGE_OK : no_memory();
#define T(expr)                                    \
  do {                                             \
    if ((s = (expr)) != DATAMUNGE_OK) goto done;   \
  } while (0)
  if (s != DATAMUNGE_OK) goto done;
  T(copy(p0, &p));
  T(datamunge_algebra_multivariate_polynomial_from_terms(n, NULL, NULL, 0, &remainder));
  while (p.num_terms) {
    size_t lpi = 0;
    T(datamunge_algebra_multivariate_polynomial_leading_term(&p, order, &lpi));
    const int* lp = p.exponents + lpi * w;
    const double lpc = p.coefficients[lpi];
    bool divided = false;
    for (size_t k = 0; k < count; ++k) {
      const Poly* g = &basis[k];
      if (!g->num_terms) continue;
      size_t lgi = 0;
      T(datamunge_algebra_multivariate_polynomial_leading_term(g, order, &lgi));
      const int* lg = g->exponents + lgi * w;
      if (!divides(lg, lp, w)) continue;
      for (size_t i = 0; i < w; ++i) exp[i] = lp[i] - lg[i];
      T(monomial(n, exp, lpc / g->coefficients[lgi], &term));
      T(datamunge_algebra_multivariate_polynomial_multiply(g, &term, &product));
      T(datamunge_algebra_multivariate_polynomial_subtract(&p, &product, &next));
      replace(&p, &next);
      datamunge_algebra_MultivariatePolynomial_free(&term);
      datamunge_algebra_MultivariatePolynomial_free(&product);
      divided = true;
      break;
    }
    if (!divided) {
      T(monomial(n, lp, lpc, &term));
      T(datamunge_algebra_multivariate_polynomial_add(&remainder, &term, &next));
      replace(&remainder, &next);
      T(datamunge_algebra_multivariate_polynomial_subtract(&p, &term, &next));
      replace(&p, &next);
      datamunge_algebra_MultivariatePolynomial_free(&term);
    }
  }
  *out = remainder;
  memset(&remainder, 0, sizeof remainder);
done:
  datamunge_free(exp);
  datamunge_algebra_MultivariatePolynomial_free(&p);
  datamunge_algebra_MultivariatePolynomial_free(&remainder);
  datamunge_algebra_MultivariatePolynomial_free(&term);
  datamunge_algebra_MultivariatePolynomial_free(&product);
  datamunge_algebra_MultivariatePolynomial_free(&next);
  return s;
}

void datamunge_algebra_groebner_basis_free(Poly* basis, size_t count) {
  if (!basis) return;
  for (size_t i = 0; i < count; ++i) datamunge_algebra_MultivariatePolynomial_free(&basis[i]);
  datamunge_free(basis);
}

/** @brief Index pair. */
typedef struct Pair {
  size_t i; /**< First basis index. */
  size_t j; /**< Second basis index. */
} Pair;

/** @brief Pushes a pair.  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
static datamunge_status push_pair(Pair** pairs, size_t* size, size_t* capacity, size_t i, size_t j) {
  if (*size == *capacity) {
    const size_t cap = *capacity ? 2 * *capacity : 16;
    Pair* grown = (Pair*)datamunge_realloc(*pairs, cap * sizeof(Pair));
    if (!grown) return no_memory();
    *pairs = grown;
    *capacity = cap;
  }
  (*pairs)[*size].i = i;
  (*pairs)[(*size)++].j = j;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algebra_groebner_basis(const Poly* generators, size_t count,
                                                  datamunge_algebra_MonomialOrder order, Poly** out,
                                                  size_t* out_count) {
  *out = NULL;
  *out_count = 0;
  Poly* basis = NULL;
  size_t size = 0, capacity = 0;
  Pair* pairs = NULL;
  size_t npairs = 0, pair_capacity = 0;
  Poly sp = {0}, r = {0};
  datamunge_status s = DATAMUNGE_OK;
  for (size_t k = 0; k < count; ++k)
    if (generators[k].num_terms) ++capacity;
  capacity = capacity ? capacity : 1;
  basis = (Poly*)datamunge_calloc(capacity, sizeof(Poly));
  if (!basis) return no_memory();
  for (size_t k = 0; k < count; ++k)
    if (generators[k].num_terms) {
      T(copy(&generators[k], &basis[size]));
      ++size;
    }
  for (size_t i = 0; i < size; ++i)
    for (size_t j = i + 1; j < size; ++j) T(push_pair(&pairs, &npairs, &pair_capacity, i, j));
  while (npairs) {
    const Pair pr = pairs[--npairs];
    T(datamunge_algebra_groebner_s_polynomial(&basis[pr.i], &basis[pr.j], order, &sp));
    T(datamunge_algebra_multivariate_reduce(&sp, basis, size, order, &r));
    datamunge_algebra_MultivariatePolynomial_free(&sp);
    if (r.num_terms) {
      for (size_t k = 0; k < size; ++k) T(push_pair(&pairs, &npairs, &pair_capacity, k, size));
      if (size == capacity) {
        Poly* grown = (Poly*)datamunge_realloc(basis, 2 * capacity * sizeof(Poly));
        if (!grown) T(no_memory());
        basis = grown;
        capacity *= 2;
      }
      basis[size++] = r;
      memset(&r, 0, sizeof r);
    } else {
      datamunge_algebra_MultivariatePolynomial_free(&r);
    }
  }
  *out = basis;
  *out_count = size;
  basis = NULL;
done:
  datamunge_algebra_groebner_basis_free(basis, size);
  datamunge_free(pairs);
  datamunge_algebra_MultivariatePolynomial_free(&sp);
  datamunge_algebra_MultivariatePolynomial_free(&r);
  return s;
}
