/** @file polynomial.c
 *  @brief Dense univariate polynomial arithmetic over ascending coefficient arrays.
 */
#include <datamunge/algebra/polynomial.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

/** @brief The stored zero polynomial. */
static const double zero_poly[1] = {0.0};

/** @brief Reads an empty array as the zero polynomial.  @param c In/out coefficients.  @param n In/out size. */
static void normalize(const double** c, size_t* n) {
  if (!*n) {
    *c = zero_poly;
    *n = 1;
  }
}

size_t datamunge_algebra_polynomial_trim(const double* c, size_t n) {
  if (!n) return 1;
  while (n > 1 && c[n - 1] == 0.0) --n;
  return n;
}

bool datamunge_algebra_polynomial_is_zero(const double* c, size_t n) {
  normalize(&c, &n);
  return n == 1 && c[0] == 0.0;
}

double datamunge_algebra_polynomial_evaluate(const double* c, size_t n, double x) {
  normalize(&c, &n);
  double result = 0.0;
  for (size_t i = n; i-- > 0;) result = result * x + c[i];
  return result;
}

size_t datamunge_algebra_polynomial_derivative(const double* c, size_t n, double* out) {
  normalize(&c, &n);
  if (n <= 1) {
    out[0] = 0.0;
    return 1;
  }
  for (size_t i = 1; i < n; ++i) out[i - 1] = c[i] * (double)i;
  return datamunge_algebra_polynomial_trim(out, n - 1);
}

size_t datamunge_algebra_polynomial_antiderivative(const double* c, size_t n, double* out) {
  normalize(&c, &n);
  out[0] = 0.0;
  for (size_t i = 0; i < n; ++i) out[i + 1] = c[i] / (double)(i + 1);
  return datamunge_algebra_polynomial_trim(out, n + 1);
}

size_t datamunge_algebra_polynomial_add(const double* a, size_t na, const double* b, size_t nb, bool subtract,
                                        double* out) {
  normalize(&a, &na);
  normalize(&b, &nb);
  const size_t n = na < nb ? nb : na;
  for (size_t i = 0; i < n; ++i) out[i] = 0.0;
  for (size_t i = 0; i < na; ++i) out[i] += a[i];
  if (subtract)
    for (size_t i = 0; i < nb; ++i) out[i] -= b[i];
  else
    for (size_t i = 0; i < nb; ++i) out[i] += b[i];
  return datamunge_algebra_polynomial_trim(out, n);
}

size_t datamunge_algebra_polynomial_multiply(const double* a, size_t na, const double* b, size_t nb, double* out) {
  normalize(&a, &na);
  normalize(&b, &nb);
  if (datamunge_algebra_polynomial_is_zero(a, na) || datamunge_algebra_polynomial_is_zero(b, nb)) {
    out[0] = 0.0;
    return 1;
  }
  const size_t n = na + nb - 1;
  for (size_t i = 0; i < n; ++i) out[i] = 0.0;
  for (size_t i = 0; i < na; ++i)
    for (size_t j = 0; j < nb; ++j) out[i + j] += a[i] * b[j];
  return datamunge_algebra_polynomial_trim(out, n);
}

size_t datamunge_algebra_polynomial_scale(const double* c, size_t n, double factor, double* out) {
  normalize(&c, &n);
  for (size_t i = 0; i < n; ++i) out[i] = c[i] * factor;
  return datamunge_algebra_polynomial_trim(out, n);
}

size_t datamunge_algebra_polynomial_negate(const double* c, size_t n, double* out) {
  normalize(&c, &n);
  for (size_t i = 0; i < n; ++i) out[i] = -c[i];
  return datamunge_algebra_polynomial_trim(out, n);
}

datamunge_status datamunge_algebra_polynomial_divmod(const double* a, size_t na, const double* b, size_t nb,
                                                     double* quotient, size_t* quotient_size, double* remainder,
                                                     size_t* remainder_size) {
  normalize(&a, &na);
  normalize(&b, &nb);
  if (datamunge_algebra_polynomial_is_zero(b, nb))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "division by the zero polynomial");
  if (datamunge_algebra_polynomial_is_zero(a, na) || na < nb) {
    quotient[0] = 0.0;
    *quotient_size = 1;
    memmove(remainder, a, na * sizeof(double));
    *remainder_size = datamunge_algebra_polynomial_trim(remainder, na);
    return DATAMUNGE_OK;
  }
  const size_t dd = na - 1, ds = nb - 1;
  if (remainder != a) memmove(remainder, a, na * sizeof(double));
  for (size_t i = 0; i <= dd - ds; ++i) quotient[i] = 0.0;
  const double lead = b[ds];
  for (size_t k = dd - ds + 1; k-- > 0;) {
    const double coef = remainder[k + ds] / lead;
    quotient[k] = coef;
    for (size_t j = 0; j <= ds; ++j) remainder[k + j] -= coef * b[j];
  }
  *quotient_size = datamunge_algebra_polynomial_trim(quotient, dd - ds + 1);
  *remainder_size = datamunge_algebra_polynomial_trim(remainder, na);
  return DATAMUNGE_OK;
}

/** @brief Growable string buffer. */
typedef struct Buffer {
  char* data;      /**< Text. */
  size_t size;     /**< Length. */
  size_t capacity; /**< Capacity. */
  bool failed;     /**< Allocation failed. */
} Buffer;

/** @brief Appends @p s.  @param b Buffer.  @param s Text. */
static void append(Buffer* b, const char* s) {
  const size_t len = strlen(s);
  if (b->failed) return;
  if (b->size + len + 1 > b->capacity) {
    size_t cap = b->capacity ? b->capacity : 32;
    while (cap < b->size + len + 1) cap *= 2;
    char* d = (char*)datamunge_realloc(b->data, cap);
    if (!d) {
      b->failed = true;
      return;
    }
    b->data = d;
    b->capacity = cap;
  }
  memcpy(b->data + b->size, s, len + 1);
  b->size += len;
}

datamunge_status datamunge_algebra_polynomial_to_string(const double* c, size_t n, char** out) {
  normalize(&c, &n);
  *out = NULL;
  Buffer b = {NULL, 0, 0, false};
  append(&b, "");
  bool first = true;
  char number[64];
  for (size_t k = n; k-- > 0;) {
    const double v = c[k];
    if (v == 0.0 && !(first && k == 0)) continue;
    if (!first)
      append(&b, v < 0 ? " - " : " + ");
    else if (v < 0)
      append(&b, "-");
    const double mag = fabs(v);
    if (k == 0 || mag != 1.0) {
      datamunge_text_snprintf(number, sizeof number, "%g", mag);
      append(&b, number);
    }
    if (k > 0) {
      append(&b, "x");
      if (k > 1) {
        snprintf(number, sizeof number, "^%zu", k);
        append(&b, number);
      }
    }
    first = false;
  }
  if (b.failed) {
    datamunge_free(b.data);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "polynomial: out of memory");
  }
  *out = b.data;
  return DATAMUNGE_OK;
}
