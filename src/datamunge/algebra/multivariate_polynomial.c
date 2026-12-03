/** @file multivariate_polynomial.c
 *  @brief Sorted-term sparse multivariate polynomials with ordered term accumulation.
 */
#include <datamunge/algebra/multivariate_polynomial.h>
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef datamunge_algebra_MultivariatePolynomial mp_poly;

#define MP_OOM "multivariate polynomial: out of memory"

void datamunge_algebra_MultivariatePolynomial_free(mp_poly* p) {
  if (!p) return;
  datamunge_free(p->exponents);
  datamunge_free(p->coefficients);
  memset(p, 0, sizeof *p);
}

/** @brief Lexicographic comparison of two exponent rows (the std::map<std::vector<int>> key order). */
static int mp_lex(const int* a, const int* b, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
  return 0;
}

/** @brief Ordered (exponent row, coefficient) contributions. */
typedef struct mp_seq {
  const int* rows;
  const double* coefs;
  size_t count, width;
} mp_seq;

/** @brief Stable merge sort of contribution indices by exponent row. */
static void mp_sort(size_t* a, size_t* tmp, size_t count, const mp_seq* s) {
  for (size_t width = 1; width < count; width *= 2) {
    for (size_t lo = 0; lo < count; lo += 2 * width) {
      const size_t mid = lo + width < count ? lo + width : count;
      const size_t hi = lo + 2 * width < count ? lo + 2 * width : count;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi)
        tmp[k++] = mp_lex(s->rows + a[j] * s->width, s->rows + a[i] * s->width, s->width) < 0 ? a[j++] : a[i++];
      while (i < mid) tmp[k++] = a[i++];
      while (j < hi) tmp[k++] = a[j++];
    }
    memcpy(a, tmp, count * sizeof *a);
    if (width > SIZE_MAX / 4) break;
  }
}

/** @brief Accumulates the contributions in order into an empty polynomial: per exponent row, the
 *         first nonzero contribution creates the term, later ones add to it, and a zero sum
 *         removes it. */
static datamunge_status mp_fold(int num_variables, const mp_seq* s, mp_poly* out) {
  memset(out, 0, sizeof *out);
  out->num_variables = num_variables;
  const size_t n = s->count, w = s->width;
  if (!n) return DATAMUNGE_OK;
  if (n > SIZE_MAX / sizeof(size_t) / 2 || (w && n > SIZE_MAX / sizeof(int) / w))
    return datamunge_error(DATAMUNGE_NO_MEMORY, MP_OOM);
  size_t* order = (size_t*)datamunge_alloc(n * sizeof(size_t));
  size_t* tmp = (size_t*)datamunge_alloc(n * sizeof(size_t));
  out->exponents = (int*)datamunge_alloc((w ? n * w : 1) * sizeof(int));
  out->coefficients = (double*)datamunge_alloc(n * sizeof(double));
  if (!order || !tmp || !out->exponents || !out->coefficients) {
    datamunge_free(order);
    datamunge_free(tmp);
    datamunge_algebra_MultivariatePolynomial_free(out);
    return datamunge_error(DATAMUNGE_NO_MEMORY, MP_OOM);
  }
  for (size_t i = 0; i < n; ++i) order[i] = i;
  mp_sort(order, tmp, n, s);
  size_t i = 0;
  while (i < n) {
    const int* key = s->rows + order[i] * w;
    int present = 0;
    double value = 0;
    for (; i < n && mp_lex(s->rows + order[i] * w, key, w) == 0; ++i) {
      const double coef = s->coefs[order[i]];
      if (!present) {
        if (coef != 0.0) {
          present = 1;
          value = coef;
        }
      } else {
        /* A NaN contribution's own payload wins (as the original compiled map update produced
         * for NaN + NaN on x86); otherwise an ordinary sum. */
        value = isnan(coef) ? coef : value + coef;
        if (value == 0.0) present = 0;
      }
    }
    if (present) {
      if (w) memcpy(out->exponents + out->num_terms * w, key, w * sizeof(int));
      out->coefficients[out->num_terms++] = value;
    }
  }
  datamunge_free(order);
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algebra_multivariate_polynomial_from_terms(int num_variables, const int* exponents,
                                                                      const double* coefficients, size_t count,
                                                                      mp_poly* out) {
  if (num_variables < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "num_variables must be nonnegative");
  mp_seq s = {exponents, coefficients, count, (size_t)num_variables};
  return mp_fold(num_variables, &s, out);
}

datamunge_status datamunge_algebra_multivariate_polynomial_evaluate(const mp_poly* p, const double* point,
                                                                    size_t point_size, double* out) {
  if ((int)point_size != p->num_variables)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "point must have num_variables entries");
  const size_t w = (size_t)p->num_variables;
  double total = 0.0;
  for (size_t t = 0; t < p->num_terms; ++t) {
    double value = p->coefficients[t];
    for (size_t v = 0; v < w; ++v) value *= pow(point[v], (double)p->exponents[t * w + v]);
    total += value;
  }
  *out = total;
  return DATAMUNGE_OK;
}

static datamunge_status mp_compatible(const mp_poly* a, const mp_poly* b) {
  if (a->num_variables != b->num_variables)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "polynomials must have the same number of variables");
  return DATAMUNGE_OK;
}

/** @brief a's terms followed by sign * b's terms, folded. */
static datamunge_status mp_combine(const mp_poly* a, const mp_poly* b, double sign, mp_poly* out) {
  DATAMUNGE_TRY(mp_compatible(a, b));
  const size_t w = (size_t)a->num_variables, n = a->num_terms + b->num_terms;
  int* rows = (int*)datamunge_alloc((w && n ? n * w : 1) * sizeof(int));
  double* coefs = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  if (!rows || !coefs) {
    datamunge_free(rows);
    datamunge_free(coefs);
    return datamunge_error(DATAMUNGE_NO_MEMORY, MP_OOM);
  }
  if (w) {
    if (a->num_terms) memcpy(rows, a->exponents, a->num_terms * w * sizeof(int));
    if (b->num_terms) memcpy(rows + a->num_terms * w, b->exponents, b->num_terms * w * sizeof(int));
  }
  for (size_t i = 0; i < a->num_terms; ++i) coefs[i] = a->coefficients[i];
  for (size_t i = 0; i < b->num_terms; ++i) coefs[a->num_terms + i] = sign < 0 ? -b->coefficients[i] : b->coefficients[i];
  mp_seq s = {rows, coefs, n, w};
  const datamunge_status st = mp_fold(a->num_variables, &s, out);
  datamunge_free(rows);
  datamunge_free(coefs);
  return st;
}

datamunge_status datamunge_algebra_multivariate_polynomial_add(const mp_poly* a, const mp_poly* b, mp_poly* out) {
  return mp_combine(a, b, 1.0, out);
}

datamunge_status datamunge_algebra_multivariate_polynomial_subtract(const mp_poly* a, const mp_poly* b, mp_poly* out) {
  return mp_combine(a, b, -1.0, out);
}

datamunge_status datamunge_algebra_multivariate_polynomial_multiply(const mp_poly* a, const mp_poly* b, mp_poly* out) {
  DATAMUNGE_TRY(mp_compatible(a, b));
  const size_t w = (size_t)a->num_variables;
  if (b->num_terms && a->num_terms > SIZE_MAX / b->num_terms) return datamunge_error(DATAMUNGE_NO_MEMORY, MP_OOM);
  const size_t n = a->num_terms * b->num_terms;
  if (w && n > SIZE_MAX / sizeof(int) / w) return datamunge_error(DATAMUNGE_NO_MEMORY, MP_OOM);
  int* rows = (int*)datamunge_alloc((w && n ? n * w : 1) * sizeof(int));
  double* coefs = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  if (!rows || !coefs) {
    datamunge_free(rows);
    datamunge_free(coefs);
    return datamunge_error(DATAMUNGE_NO_MEMORY, MP_OOM);
  }
  size_t k = 0;
  for (size_t i = 0; i < a->num_terms; ++i)
    for (size_t j = 0; j < b->num_terms; ++j, ++k) {
      for (size_t v = 0; v < w; ++v) rows[k * w + v] = a->exponents[i * w + v] + b->exponents[j * w + v];
      coefs[k] = a->coefficients[i] * b->coefficients[j];
    }
  mp_seq s = {rows, coefs, n, w};
  const datamunge_status st = mp_fold(a->num_variables, &s, out);
  datamunge_free(rows);
  datamunge_free(coefs);
  return st;
}

datamunge_status datamunge_algebra_multivariate_polynomial_scale(const mp_poly* p, double factor, mp_poly* out) {
  const size_t w = (size_t)p->num_variables, n = p->num_terms;
  double* coefs = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  if (!coefs) return datamunge_error(DATAMUNGE_NO_MEMORY, MP_OOM);
  for (size_t i = 0; i < n; ++i) coefs[i] = p->coefficients[i] * factor;
  mp_seq s = {p->exponents, coefs, n, w};
  const datamunge_status st = mp_fold(p->num_variables, &s, out);
  datamunge_free(coefs);
  return st;
}

datamunge_status datamunge_algebra_multivariate_polynomial_leading_term(const mp_poly* p,
                                                                        datamunge_algebra_MonomialOrder order,
                                                                        size_t* index) {
  if (!p->num_terms) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "the zero polynomial has no leading term");
  const size_t w = (size_t)p->num_variables;
  size_t best = 0;
  for (size_t t = 1; t < p->num_terms; ++t)
    if (datamunge_algebra_compare_monomials(p->exponents + t * w, p->exponents + best * w, w, order) > 0) best = t;
  *index = best;
  return DATAMUNGE_OK;
}

/** @brief Growable NUL-terminated text buffer. */
typedef struct mp_text {
  char* data;
  size_t size, cap;
  int failed;
} mp_text;

static void mp_append(mp_text* t, const char* s, size_t n) {
  if (t->failed) return;
  if (t->size + n + 1 > t->cap) {
    size_t next = t->cap ? t->cap * 2 : 64;
    while (next < t->size + n + 1) next *= 2;
    char* p = (char*)datamunge_realloc(t->data, next);
    if (!p) {
      t->failed = 1;
      return;
    }
    t->data = p;
    t->cap = next;
  }
  memcpy(t->data + t->size, s, n);
  t->size += n;
  t->data[t->size] = '\0';
}

static void mp_puts(mp_text* t, const char* s) { mp_append(t, s, strlen(s)); }

datamunge_status datamunge_algebra_multivariate_polynomial_to_string(const mp_poly* p, char** out) {
  mp_text t = {NULL, 0, 0, 0};
  if (!p->num_terms) {
    mp_puts(&t, "0");
  } else {
    const size_t w = (size_t)p->num_variables, n = p->num_terms;
    size_t* order = (size_t*)datamunge_alloc(n * sizeof(size_t));
    size_t* tmp = (size_t*)datamunge_alloc(n * sizeof(size_t));
    if (!order || !tmp) {
      datamunge_free(order);
      datamunge_free(tmp);
      return datamunge_error(DATAMUNGE_NO_MEMORY, MP_OOM);
    }
    for (size_t i = 0; i < n; ++i) order[i] = i;
    /* Descending grevlex; distinct exponent rows make the order total, so any sort agrees. */
    for (size_t width = 1; width < n; width *= 2) {
      for (size_t lo = 0; lo < n; lo += 2 * width) {
        const size_t mid = lo + width < n ? lo + width : n;
        const size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
        size_t i = lo, j = mid, k = lo;
        while (i < mid && j < hi)
          tmp[k++] = datamunge_algebra_compare_monomials(p->exponents + order[j] * w, p->exponents + order[i] * w, w,
                                                         DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_GREVLEX) > 0
                         ? order[j++]
                         : order[i++];
        while (i < mid) tmp[k++] = order[i++];
        while (j < hi) tmp[k++] = order[j++];
      }
      memcpy(order, tmp, n * sizeof *order);
      if (width > SIZE_MAX / 4) break;
    }
    char buf[64];
    for (size_t r = 0; r < n; ++r) {
      const size_t term = order[r];
      const double coef = p->coefficients[term];
      if (r) mp_puts(&t, coef < 0 ? " - " : " + ");
      else if (coef < 0) mp_puts(&t, "-");
      const double mag = fabs(coef);
      int any_var = 0;
      for (size_t v = 0; v < w; ++v)
        if (p->exponents[term * w + v] != 0) any_var = 1;
      if (!any_var || mag != 1.0) {
        datamunge_text_snprintf(buf, sizeof buf, "%g", mag);
        mp_puts(&t, buf);
      }
      for (size_t v = 0; v < w; ++v) {
        const int e = p->exponents[term * w + v];
        if (e == 0) continue;
        snprintf(buf, sizeof buf, "x%zu", v);
        mp_puts(&t, buf);
        if (e > 1) {
          snprintf(buf, sizeof buf, "^%d", e);
          mp_puts(&t, buf);
        }
      }
    }
    datamunge_free(order);
    datamunge_free(tmp);
  }
  if (t.failed) {
    datamunge_free(t.data);
    return datamunge_error(DATAMUNGE_NO_MEMORY, MP_OOM);
  }
  *out = t.data;
  return DATAMUNGE_OK;
}
