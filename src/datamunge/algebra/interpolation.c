/** @file interpolation.c
 *  @brief Lagrange and Newton polynomial interpolation over the polynomial kernels.
 */
#include <datamunge/algebra/interpolation.h>

#include "detail/poly_buf.h"

#include <string.h>

/** @brief Copies @p p (length <= capacity by construction) to the caller's buffer. */
static void emit(const dm_poly* p, double* out, size_t* out_size) {
  memcpy(out, p->c, p->n * sizeof(double));
  *out_size = p->n;
}

datamunge_status datamunge_algebra_lagrange_interpolate(const double* xs, size_t nx, const double* ys, size_t ny,
                                                        double* out, size_t* out_size) {
  if (nx != ny || nx == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "xs/ys must be the same nonzero size");
  dm_poly result = DM_POLY_INIT, basis = DM_POLY_INIT, factor = DM_POLY_INIT;
  datamunge_status s = dm_poly_constant(&result, 0.0);
  for (size_t i = 0; s == DATAMUNGE_OK && i < nx; ++i) {
    s = dm_poly_constant(&basis, 1.0);
    double denom = 1.0;
    for (size_t j = 0; s == DATAMUNGE_OK && j < nx; ++j) {
      if (i == j) continue;
      if (xs[j] == xs[i]) {
        s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "xs must not contain duplicate values");
        break;
      }
      const double lin[2] = {-xs[j], 1.0};
      s = dm_poly_from(&factor, lin, 2);
      if (s == DATAMUNGE_OK) s = dm_poly_mul(&basis, &basis, &factor);
      denom *= (xs[i] - xs[j]);
    }
    if (s == DATAMUNGE_OK) s = dm_poly_scale(&basis, &basis, ys[i] / denom);
    if (s == DATAMUNGE_OK) s = dm_poly_add(&result, &result, &basis, false);
  }
  if (s == DATAMUNGE_OK) emit(&result, out, out_size);
  dm_poly_free(&result);
  dm_poly_free(&basis);
  dm_poly_free(&factor);
  return s;
}

datamunge_status datamunge_algebra_newton_interpolate(const double* xs, size_t nx, const double* ys, size_t ny,
                                                      double* out, size_t* out_size) {
  if (nx != ny || nx == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "xs/ys must be the same nonzero size");
  const int n = (int)nx;
  double* coef = (double*)datamunge_alloc(nx * sizeof(double));
  if (!coef) return dm_poly_no_memory();
  memcpy(coef, ys, nx * sizeof(double));
  datamunge_status s = DATAMUNGE_OK;
  for (int j = 1; j < n && s == DATAMUNGE_OK; ++j) {
    for (int i = n - 1; i >= j; --i) {
      const size_t si = (size_t)i;
      if (xs[si] == xs[(size_t)(i - j)]) {
        s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "xs must not contain duplicate values");
        break;
      }
      coef[si] = (coef[si] - coef[si - 1]) / (xs[si] - xs[(size_t)(i - j)]);
    }
  }
  dm_poly result = DM_POLY_INIT, factor = DM_POLY_INIT, constant = DM_POLY_INIT;
  if (s == DATAMUNGE_OK) s = dm_poly_constant(&result, coef[(size_t)(n - 1)]);
  for (int k = n - 2; k >= 0 && s == DATAMUNGE_OK; --k) {
    const double lin[2] = {-xs[(size_t)k], 1.0};
    s = dm_poly_from(&factor, lin, 2);
    if (s == DATAMUNGE_OK) s = dm_poly_mul(&result, &result, &factor);
    if (s == DATAMUNGE_OK) s = dm_poly_constant(&constant, coef[(size_t)k]);
    if (s == DATAMUNGE_OK) s = dm_poly_add(&result, &result, &constant, false);
  }
  if (s == DATAMUNGE_OK) emit(&result, out, out_size);
  dm_poly_free(&result);
  dm_poly_free(&factor);
  dm_poly_free(&constant);
  datamunge_free(coef);
  return s;
}
