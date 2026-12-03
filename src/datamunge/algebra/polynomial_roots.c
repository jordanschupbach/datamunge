/** @file polynomial_roots.c
 *  @brief Durand-Kerner complex roots and Rational Root Theorem search.
 */
#include <datamunge/algebra/polynomial_roots.h>

#include <datamunge/algebra/poly_gcd.h>
#include <datamunge/algebra/polynomial.h>
#include <datamunge/algebra/sturm.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_algebra_Complex cplx;

static cplx c_make(double re, double im) {
  cplx r;
  r.re = re;
  r.im = im;
  return r;
}
static cplx c_add(cplx a, cplx b) { return c_make(a.re + b.re, a.im + b.im); }
static cplx c_sub(cplx a, cplx b) { return c_make(a.re - b.re, a.im - b.im); }
static cplx c_mul(cplx a, cplx b) { return c_make(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re); }
static cplx c_div(cplx a, cplx b) {
  const double denom = b.re * b.re + b.im * b.im;
  return c_make((a.re * b.re + a.im * b.im) / denom, (a.im * b.re - a.re * b.im) / denom);
}
static double c_abs(cplx a) { return sqrt(a.re * a.re + a.im * a.im); }

/* Horner evaluation at a complex point (coefficients from the highest down). */
static cplx c_eval(const double* c, size_t n, cplx x) {
  cplx result = c_make(0.0, 0.0);
  size_t i;
  for (i = n; i-- > 0;) result = c_add(c_mul(result, x), c_make(c[i], 0.0));
  return result;
}

/* Trimmed copy of (c, n) into a fresh buffer of capacity max(n, 1); empty input is {0}. */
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

datamunge_status datamunge_algebra_complex_roots(const double* c, size_t n, size_t max_iterations, double tolerance,
                                                 datamunge_algebra_Complex** out, size_t* count) {
  const double kPi = 3.14159265358979323846;
  double *mp, cb, bound;
  size_t len, iter;
  int deg, k, j;
  cplx* z;
  *out = NULL;
  *count = 0;
  mp = trimmed_copy(c, n, &len);
  if (!mp) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  if ((int)len - 1 <= 0) {
    datamunge_free(mp);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "complex_roots: p must have degree >= 1");
  }
  len = datamunge_algebra_monic(mp, len, mp);
  deg = (int)len - 1;
  cb = datamunge_algebra_cauchy_root_bound(mp, len);
  bound = 1.0 < cb ? cb : 1.0; /* std::max(1.0, cb) */

  z = (cplx*)datamunge_alloc((size_t)deg * sizeof(cplx));
  if (!z) {
    datamunge_free(mp);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  for (k = 0; k < deg; ++k) {
    const double angle = 2.0 * kPi * (double)k / (double)deg + 0.5;
    z[k] = c_make(bound * cos(angle), bound * sin(angle));
  }
  for (iter = 0; iter < max_iterations; ++iter) {
    double max_delta = 0.0;
    for (k = 0; k < deg; ++k) {
      cplx denom = c_make(1.0, 0.0), delta;
      double a;
      for (j = 0; j < deg; ++j) {
        if (j == k) continue;
        denom = c_mul(denom, c_sub(z[k], z[j]));
      }
      delta = c_div(c_eval(mp, len, z[k]), denom);
      z[k] = c_sub(z[k], delta);
      a = c_abs(delta);
      max_delta = max_delta < a ? a : max_delta; /* std::max(max_delta, a) */
    }
    if (max_delta < tolerance) break;
  }
  datamunge_free(mp);
  *out = z;
  *count = (size_t)deg;
  return DATAMUNGE_OK;
}

/* Positive divisors of value in discovery order (d, value / d pairs for d <= sqrt(value)). */
static datamunge_status divisors_of(int64_t value, int64_t** out, size_t* count) {
  size_t cap = 16, k = 0;
  int64_t d;
  int64_t* divs = (int64_t*)datamunge_alloc(cap * sizeof(int64_t));
  if (!divs) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  for (d = 1; d * d <= value; ++d) {
    if (value % d == 0) {
      if (k + 2 > cap) {
        int64_t* grown = (int64_t*)datamunge_realloc(divs, 2 * cap * sizeof(int64_t));
        if (!grown) {
          datamunge_free(divs);
          return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
        }
        divs = grown;
        cap *= 2;
      }
      divs[k++] = d;
      if (d != value / d) divs[k++] = value / d;
    }
  }
  *out = divs;
  *count = k;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algebra_rational_roots(const double* c, size_t n, double tolerance, double** out,
                                                  size_t* count) {
  double *p = NULL, *reduced = NULL, *roots = NULL;
  int64_t *coeffs = NULL, *da = NULL, *db = NULL;
  size_t len, i, shift, m, nroots = 0, cap = 0, na = 0, nb = 0, ia, ib;
  int64_t constant_term, leading_term;
  datamunge_status st = DATAMUNGE_OK;
  *out = NULL;
  *count = 0;
  p = trimmed_copy(c, n, &len);
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  if ((int)len - 1 <= 0) goto done;

  coeffs = (int64_t*)datamunge_alloc(len * sizeof(int64_t));
  if (!coeffs) goto oom;
  for (i = 0; i < len; ++i) {
    const double rounded = round(p[i]);
    if (fabs(p[i] - rounded) > tolerance) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rational_roots: p must have (near-)integer coefficients");
      goto done;
    }
    coeffs[i] = (int64_t)rounded;
  }
  cap = 1;
  roots = (double*)datamunge_alloc(cap * sizeof(double));
  if (!roots) goto oom;

  /* Factor out x: a run of zero low-order coefficients means 0 is a root. */
  shift = 0;
  while (shift + 1 < len && coeffs[shift] == 0) ++shift;
  if (shift > 0) roots[nroots++] = 0.0;
  m = len - shift;
  if (m > 1) {
    constant_term = llabs(coeffs[shift]);
    leading_term = llabs(coeffs[len - 1]);
    reduced = (double*)datamunge_alloc(m * sizeof(double));
    if (!reduced) goto oom;
    for (i = 0; i < m; ++i) reduced[i] = (double)coeffs[shift + i];
    m = datamunge_algebra_polynomial_trim(reduced, m);
    st = divisors_of(constant_term, &da, &na);
    if (st == DATAMUNGE_OK) st = divisors_of(leading_term, &db, &nb);
    if (st != DATAMUNGE_OK) goto done;
    for (ia = 0; ia < na; ++ia)
      for (ib = 0; ib < nb; ++ib) {
        int s;
        for (s = 0; s < 2; ++s) {
          const double sign = s == 0 ? 1.0 : -1.0;
          const double candidate = sign * (double)da[ia] / (double)db[ib];
          int duplicate = 0;
          size_t r;
          if (fabs(datamunge_algebra_polynomial_evaluate(reduced, m, candidate)) > tolerance) continue;
          for (r = 0; r < nroots && !duplicate; ++r) duplicate = fabs(roots[r] - candidate) < 1e-9;
          if (duplicate) continue;
          if (nroots == cap) {
            double* grown = (double*)datamunge_realloc(roots, 2 * cap * sizeof(double));
            if (!grown) goto oom;
            roots = grown;
            cap *= 2;
          }
          roots[nroots++] = candidate;
        }
      }
  }
  /* Insertion sort: the roots are pairwise distinct, so the order is unique. */
  for (i = 1; i < nroots; ++i) {
    const double v = roots[i];
    size_t j = i;
    while (j > 0 && v < roots[j - 1]) {
      roots[j] = roots[j - 1];
      --j;
    }
    roots[j] = v;
  }
  if (nroots) {
    *out = roots;
    *count = nroots;
    roots = NULL;
  }
  goto done;
oom:
  st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
done:
  datamunge_free(p);
  datamunge_free(reduced);
  datamunge_free(roots);
  datamunge_free(coeffs);
  datamunge_free(da);
  datamunge_free(db);
  return st;
}
