/** @file poly_gcd.c
 *  @brief Monic normalization and Euclidean / pseudo-remainder polynomial GCDs.
 */
#include <datamunge/algebra/poly_gcd.h>

#include "detail/poly_buf.h"

#include <math.h>
#include <string.h>

void datamunge_algebra_PolyExtendedGcdResult_free(datamunge_algebra_PolyExtendedGcdResult* result) {
  if (!result) return;
  datamunge_free(result->gcd);
  datamunge_free(result->s);
  datamunge_free(result->t);
  memset(result, 0, sizeof *result);
}

size_t datamunge_algebra_monic(const double* c, size_t n, double* out) {
  static const double zero[1] = {0.0};
  if (!n) {
    c = zero;
    n = 1;
  }
  n = datamunge_algebra_polynomial_trim(c, n);
  if (datamunge_algebra_polynomial_is_zero(c, n)) {
    out[0] = c[0];
    return 1;
  }
  return datamunge_algebra_polynomial_scale(c, n, 1.0 / c[n - 1], out);
}

/** @brief monic() of an owned polynomial, in place. */
static void monic_in_place(dm_poly* p) { p->n = datamunge_algebra_monic(p->c, p->n, p->c); }

/** @brief Largest coefficient magnitude, as std::max folds it (NaN never replaces the running value). */
static double max_abs(const double* c, size_t n) {
  double m = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double f = fabs(c[i]);
    m = m < f ? f : m;
  }
  return m;
}

bool datamunge_algebra_poly_is_negligible_remainder(const double* r, size_t nr, const double* ref, size_t nref,
                                                    double relative_tolerance) {
  static const double zero[1] = {0.0};
  if (!nr) {
    r = zero;
    nr = 1;
  }
  if (!nref) {
    ref = zero;
    nref = 1;
  }
  nr = datamunge_algebra_polynomial_trim(r, nr);
  nref = datamunge_algebra_polynomial_trim(ref, nref);
  if (datamunge_algebra_polynomial_is_zero(r, nr)) return true;
  const double scale = max_abs(ref, nref);
  if (scale == 0.0) return true;
  const double max_r = max_abs(r, nr);
  return max_r <= relative_tolerance * scale;
}

/** @brief detail::is_negligible_remainder(r, ref) with the default tolerance. */
static bool negligible(const dm_poly* r, const dm_poly* ref) {
  return datamunge_algebra_poly_is_negligible_remainder(r->c, r->n, ref->c, ref->n, 1e-9);
}

/** @brief Swaps two owned polynomials. */
static void swap_poly(dm_poly* a, dm_poly* b) {
  const dm_poly t = *a;
  *a = *b;
  *b = t;
}

datamunge_status datamunge_algebra_poly_gcd(const double* a_c, size_t na, const double* b_c, size_t nb, double* out,
                                            size_t* out_size) {
  dm_poly a = DM_POLY_INIT, b = DM_POLY_INIT, r = DM_POLY_INIT;
  datamunge_status s = dm_poly_from(&a, a_c, na);
  if (s == DATAMUNGE_OK) s = dm_poly_from(&b, b_c, nb);
  while (s == DATAMUNGE_OK && !dm_poly_is_zero(&b)) {
    s = dm_poly_divmod(NULL, &r, &a, &b);
    if (s != DATAMUNGE_OK) break;
    const bool zero = negligible(&r, &b);
    swap_poly(&a, &b); /* a = b */
    if (zero) s = dm_poly_constant(&b, 0.0);
    else swap_poly(&b, &r); /* b = r */
  }
  if (s == DATAMUNGE_OK) {
    monic_in_place(&a);
    memcpy(out, a.c, a.n * sizeof(double));
    *out_size = a.n;
  }
  dm_poly_free(&a);
  dm_poly_free(&b);
  dm_poly_free(&r);
  return s;
}

datamunge_status datamunge_algebra_poly_extended_gcd(const double* a_c, size_t na, const double* b_c, size_t nb,
                                                     datamunge_algebra_PolyExtendedGcdResult* out) {
  dm_poly old_r = DM_POLY_INIT, r = DM_POLY_INIT, old_s = DM_POLY_INIT, s = DM_POLY_INIT, old_t = DM_POLY_INIT,
          t = DM_POLY_INIT, q = DM_POLY_INIT, rem = DM_POLY_INIT, tmp = DM_POLY_INIT;
  datamunge_status st = dm_poly_from(&old_r, a_c, na);
  if (st == DATAMUNGE_OK) st = dm_poly_from(&r, b_c, nb);
  if (st == DATAMUNGE_OK) st = dm_poly_constant(&old_s, 1.0);
  if (st == DATAMUNGE_OK) st = dm_poly_constant(&s, 0.0);
  if (st == DATAMUNGE_OK) st = dm_poly_constant(&old_t, 0.0);
  if (st == DATAMUNGE_OK) st = dm_poly_constant(&t, 1.0);
  while (st == DATAMUNGE_OK && !dm_poly_is_zero(&r)) {
    st = dm_poly_divmod(&q, &rem, &old_r, &r);
    if (st == DATAMUNGE_OK && negligible(&rem, &r)) st = dm_poly_constant(&rem, 0.0);
    if (st != DATAMUNGE_OK) break;
    swap_poly(&old_r, &r); /* old_r = r */
    swap_poly(&r, &rem);   /* r = rem */

    st = dm_poly_mul(&tmp, &q, &s);
    if (st == DATAMUNGE_OK) st = dm_poly_add(&tmp, &old_s, &tmp, true);
    if (st != DATAMUNGE_OK) break;
    swap_poly(&old_s, &s); /* old_s = s */
    swap_poly(&s, &tmp);   /* s = new_s */

    st = dm_poly_mul(&tmp, &q, &t);
    if (st == DATAMUNGE_OK) st = dm_poly_add(&tmp, &old_t, &tmp, true);
    if (st != DATAMUNGE_OK) break;
    swap_poly(&old_t, &t);
    swap_poly(&t, &tmp);
  }
  if (st == DATAMUNGE_OK && !dm_poly_is_zero(&old_r)) {
    const double lead = dm_poly_coefficient(&old_r, dm_poly_degree(&old_r));
    st = dm_poly_scale(&old_r, &old_r, 1.0 / lead);
    if (st == DATAMUNGE_OK) st = dm_poly_scale(&old_s, &old_s, 1.0 / lead);
    if (st == DATAMUNGE_OK) st = dm_poly_scale(&old_t, &old_t, 1.0 / lead);
  }
  if (st == DATAMUNGE_OK) {
    out->gcd = old_r.c;
    out->gcd_size = old_r.n;
    out->s = old_s.c;
    out->s_size = old_s.n;
    out->t = old_t.c;
    out->t_size = old_t.n;
    old_r.c = old_s.c = old_t.c = NULL;
  }
  dm_poly_free(&old_r);
  dm_poly_free(&r);
  dm_poly_free(&old_s);
  dm_poly_free(&s);
  dm_poly_free(&old_t);
  dm_poly_free(&t);
  dm_poly_free(&q);
  dm_poly_free(&rem);
  dm_poly_free(&tmp);
  return st;
}

datamunge_status datamunge_algebra_poly_gcd_pseudo_remainder_sequence(const double* a_c, size_t na, const double* b_c,
                                                                      size_t nb, double* out, size_t* out_size) {
  dm_poly a = DM_POLY_INIT, b = DM_POLY_INIT, scaled = DM_POLY_INIT, rem = DM_POLY_INIT;
  datamunge_status s = dm_poly_from(&a, a_c, na);
  if (s == DATAMUNGE_OK) s = dm_poly_from(&b, b_c, nb);
  while (s == DATAMUNGE_OK && !dm_poly_is_zero(&b)) {
    if (dm_poly_degree(&a) < dm_poly_degree(&b)) swap_poly(&a, &b);
    if (dm_poly_is_zero(&b)) break;
    const int delta = dm_poly_degree(&a) - dm_poly_degree(&b);
    const double lc = dm_poly_coefficient(&b, dm_poly_degree(&b));
    s = dm_poly_scale(&scaled, &a, pow(lc, (double)(delta + 1)));
    if (s == DATAMUNGE_OK) s = dm_poly_divmod(NULL, &rem, &scaled, &b);
    if (s != DATAMUNGE_OK) break;
    const bool zero = negligible(&rem, &b);
    swap_poly(&a, &b); /* a = b */
    if (zero) s = dm_poly_constant(&b, 0.0);
    else swap_poly(&b, &rem);
  }
  if (s == DATAMUNGE_OK) {
    monic_in_place(&a);
    memcpy(out, a.c, a.n * sizeof(double));
    *out_size = a.n;
  }
  dm_poly_free(&a);
  dm_poly_free(&b);
  dm_poly_free(&scaled);
  dm_poly_free(&rem);
  return s;
}
