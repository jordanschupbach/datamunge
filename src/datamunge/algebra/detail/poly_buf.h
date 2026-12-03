/** @file poly_buf.h
 *  @brief Private owned-polynomial buffers over the C polynomial kernels (polynomial.h).
 *
 *  Each value mirrors a C++ datamunge::algebra::Polynomial: an owned, trimmed ascending
 *  coefficient array with at least one coefficient. Every operation computes into a fresh
 *  buffer and then replaces its output, so outputs may alias inputs. Used by the algebra
 *  units built on Polynomial (interpolation, poly_gcd, resultant, sturm). Not installed.
 */
#ifndef DATAMUNGE_SRC_ALGEBRA_DETAIL_POLY_BUF_H
#define DATAMUNGE_SRC_ALGEBRA_DETAIL_POLY_BUF_H

#include <datamunge/algebra/polynomial.h>
#include <datamunge/base/alloc.h>
#include <datamunge/base/status.h>

#include <stdbool.h>
#include <stddef.h>
#include <string.h>

/** @brief An owned trimmed polynomial (c == NULL means not yet assigned). */
typedef struct dm_poly {
  double* c; /**< Coefficients, ascending. */
  size_t n;  /**< Their number (>= 1 once assigned). */
} dm_poly;

/** @brief An unassigned polynomial. */
#define DM_POLY_INIT {NULL, 0}

/** @brief Releases @p p and leaves it unassigned. */
static inline void dm_poly_free(dm_poly* p) {
  datamunge_free(p->c);
  p->c = NULL;
  p->n = 0;
}

/** @brief Out-of-memory status for the polynomial helpers. */
static inline datamunge_status dm_poly_no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "polynomial: out of memory");
}

/** @brief Allocates a buffer of @p cap coefficients into @p out (unassigned contents). */
static inline datamunge_status dm_poly_alloc(dm_poly* out, size_t cap) {
  out->c = (double*)datamunge_alloc((cap ? cap : 1) * sizeof(double));
  out->n = 0;
  return out->c ? DATAMUNGE_OK : dm_poly_no_memory();
}

/** @brief Frees @p dst and moves @p src into it. */
static inline void dm_poly_replace(dm_poly* dst, dm_poly* src) {
  datamunge_free(dst->c);
  *dst = *src;
  src->c = NULL;
  src->n = 0;
}

/** @brief Polynomial(std::vector<double>(c, c + n)): copy, empty read as zero, trimmed. */
static inline datamunge_status dm_poly_from(dm_poly* out, const double* c, size_t n) {
  dm_poly r;
  DATAMUNGE_TRY(dm_poly_alloc(&r, n));
  if (n) memcpy(r.c, c, n * sizeof(double));
  else r.c[0] = 0.0;
  r.n = datamunge_algebra_polynomial_trim(r.c, n ? n : 1);
  dm_poly_replace(out, &r);
  return DATAMUNGE_OK;
}

/** @brief Polynomial(v). */
static inline datamunge_status dm_poly_constant(dm_poly* out, double v) { return dm_poly_from(out, &v, 1); }

/** @brief Copy of @p src. */
static inline datamunge_status dm_poly_copy(dm_poly* out, const dm_poly* src) {
  if (out == src) return DATAMUNGE_OK;
  return dm_poly_from(out, src->c, src->n);
}

/** @brief Polynomial::is_zero(). */
static inline bool dm_poly_is_zero(const dm_poly* p) { return p->n == 1 && p->c[0] == 0.0; }

/** @brief Polynomial::degree(). */
static inline int dm_poly_degree(const dm_poly* p) { return (int)p->n - 1; }

/** @brief Polynomial::coefficient(i). */
static inline double dm_poly_coefficient(const dm_poly* p, int i) {
  if (i < 0 || (size_t)i >= p->n) return 0.0;
  return p->c[i];
}

/** @brief a * b. */
static inline datamunge_status dm_poly_mul(dm_poly* out, const dm_poly* a, const dm_poly* b) {
  dm_poly r;
  DATAMUNGE_TRY(dm_poly_alloc(&r, a->n + b->n - 1));
  r.n = datamunge_algebra_polynomial_multiply(a->c, a->n, b->c, b->n, r.c);
  dm_poly_replace(out, &r);
  return DATAMUNGE_OK;
}

/** @brief a + b, or a - b when @p subtract. */
static inline datamunge_status dm_poly_add(dm_poly* out, const dm_poly* a, const dm_poly* b, bool subtract) {
  dm_poly r;
  DATAMUNGE_TRY(dm_poly_alloc(&r, a->n < b->n ? b->n : a->n));
  r.n = datamunge_algebra_polynomial_add(a->c, a->n, b->c, b->n, subtract, r.c);
  dm_poly_replace(out, &r);
  return DATAMUNGE_OK;
}

/** @brief a * factor. */
static inline datamunge_status dm_poly_scale(dm_poly* out, const dm_poly* a, double factor) {
  dm_poly r;
  DATAMUNGE_TRY(dm_poly_alloc(&r, a->n));
  r.n = datamunge_algebra_polynomial_scale(a->c, a->n, factor, r.c);
  dm_poly_replace(out, &r);
  return DATAMUNGE_OK;
}

/** @brief -a. */
static inline datamunge_status dm_poly_negate(dm_poly* out, const dm_poly* a) {
  dm_poly r;
  DATAMUNGE_TRY(dm_poly_alloc(&r, a->n));
  r.n = datamunge_algebra_polynomial_negate(a->c, a->n, r.c);
  dm_poly_replace(out, &r);
  return DATAMUNGE_OK;
}

/** @brief a'. */
static inline datamunge_status dm_poly_derivative(dm_poly* out, const dm_poly* a) {
  dm_poly r;
  DATAMUNGE_TRY(dm_poly_alloc(&r, a->n > 1 ? a->n - 1 : 1));
  r.n = datamunge_algebra_polynomial_derivative(a->c, a->n, r.c);
  dm_poly_replace(out, &r);
  return DATAMUNGE_OK;
}

/** @brief a = q b + r (either output may be NULL to discard it). */
static inline datamunge_status dm_poly_divmod(dm_poly* q, dm_poly* rem, const dm_poly* a, const dm_poly* b) {
  dm_poly qq, rr;
  DATAMUNGE_TRY(dm_poly_alloc(&qq, a->n));
  datamunge_status s = dm_poly_alloc(&rr, a->n);
  if (s != DATAMUNGE_OK) {
    dm_poly_free(&qq);
    return s;
  }
  s = datamunge_algebra_polynomial_divmod(a->c, a->n, b->c, b->n, qq.c, &qq.n, rr.c, &rr.n);
  if (s != DATAMUNGE_OK) {
    dm_poly_free(&qq);
    dm_poly_free(&rr);
    return s;
  }
  if (q) dm_poly_replace(q, &qq);
  else dm_poly_free(&qq);
  if (rem) dm_poly_replace(rem, &rr);
  else dm_poly_free(&rr);
  return DATAMUNGE_OK;
}

#endif /* DATAMUNGE_SRC_ALGEBRA_DETAIL_POLY_BUF_H */
