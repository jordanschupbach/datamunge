/** @file least_squares.c
 *  @brief Instantiates least_squares_impl.h; least_squares_accuracy for double data. */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/linalg/least_squares.h>

#include <math.h>

#define DM_T double
#define DM_S f64
#define DM_SQRT sqrt
#include "least_squares_impl.h"

#define DM_T float
#define DM_S f32
#define DM_SQRT sqrtf
#include "least_squares_impl.h"

#define DM_T long double
#define DM_S ld
#define DM_SQRT sqrtl
#include "least_squares_impl.h"

const char* datamunge_linalg_least_squares_method_name(datamunge_linalg_LeastSquaresMethod method) {
  switch (method) {
    case DATAMUNGE_LINALG_LEAST_SQUARES_NORMAL_EQUATIONS: return "normal equations";
    case DATAMUNGE_LINALG_LEAST_SQUARES_HOUSEHOLDER_QR: return "Householder QR";
    case DATAMUNGE_LINALG_LEAST_SQUARES_SVD: return "SVD";
  }
  return "?";
}

/* kappa_2 of an m x n matrix from its singular values (scratch sized for the SVD). */
static datamunge_status condition_f64(datamunge_cmat_f64 A, double* out) {
  const size_t m = A.rows, n = A.cols, k = m < n ? m : n;
  double* U = (double*)datamunge_calloc(m * k + 1, sizeof(double));
  double* V = (double*)datamunge_calloc(n * k + 1, sizeof(double));
  double* s = (double*)datamunge_calloc(k + 1, sizeof(double));
  datamunge_status status = DATAMUNGE_OK;
  if (!U || !V || !s) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "least_squares: out of memory");
  } else {
    datamunge_linalg_SVDInfo info;
    status = datamunge_linalg_svd_f64(A, 0.0, 60, datamunge_mat_f64_of(U, m, k), s, datamunge_mat_f64_of(V, n, k), &info);
    if (status == DATAMUNGE_OK) *out = datamunge_linalg_SVDDecomposition_condition_number_f64(s, k);
  }
  datamunge_free(U);
  datamunge_free(V);
  datamunge_free(s);
  return status;
}

datamunge_status datamunge_linalg_least_squares_accuracy(datamunge_cmat_f64 X, const double* y, size_t n,
                                                         double* reference,
                                                         datamunge_linalg_LeastSquaresAccuracy* accuracy) {
  const size_t rows = X.rows, p = X.cols, k = rows < p ? rows : p;
  datamunge_status status = DATAMUNGE_OK;
  /* long double copies, SVD factors, reference and fitted values; double scratch */
  long double* XL = (long double*)datamunge_calloc(rows * p + 1, sizeof(long double));
  long double* yl = (long double*)datamunge_calloc(n + 1, sizeof(long double));
  long double* U = (long double*)datamunge_calloc(rows * k + 1, sizeof(long double));
  long double* V = (long double*)datamunge_calloc(p * k + 1, sizeof(long double));
  long double* s = (long double*)datamunge_calloc(k + 1, sizeof(long double));
  long double* ref = (long double*)datamunge_calloc(p + 1, sizeof(long double));
  long double* fitted = (long double*)datamunge_calloc(rows + 1, sizeof(long double));
  double* Xe = (double*)datamunge_calloc(rows * p + 1, sizeof(double));
  double* coef = (double*)datamunge_calloc(p + 1, sizeof(double));
  double* resid = (double*)datamunge_calloc(rows + 1, sizeof(double));
  if (!XL || !yl || !U || !V || !s || !ref || !fitted || !Xe || !coef || !resid) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "least_squares: out of memory");
    goto done;
  }
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < p; ++j) XL[i * p + j] = datamunge_cmat_f64_get(X, i, j);
  for (size_t i = 0; i < n; ++i) yl[i] = y[i];
  {
    datamunge_linalg_SVDInfo info;
    const datamunge_cmat_ld XLc = datamunge_cmat_ld_of(XL, rows, p);
    status = datamunge_linalg_svd_ld(XLc, 0.0L, 60, datamunge_mat_ld_of(U, rows, k), s, datamunge_mat_ld_of(V, p, k), &info);
    if (status != DATAMUNGE_OK) goto done;
    status = datamunge_linalg_SVDDecomposition_solve_ld(datamunge_cmat_ld_of(U, rows, k), s, datamunge_cmat_ld_of(V, p, k),
                                                        1e-30L, datamunge_cvec_ld_of(yl, n), datamunge_vec_ld_of(ref, p));
    if (status != DATAMUNGE_OK) goto done;
    for (size_t j = 0; j < p; ++j) reference[j] = (double)ref[j];
    status = datamunge_linalg_dense_matvec_ld(XLc, datamunge_cvec_ld_of(ref, p), datamunge_vec_ld_of(fitted, rows));
    if (status != DATAMUNGE_OK) goto done;
  }
  {
    long double rr = 0, ff = 0;
    for (size_t i = 0; i < n; ++i) {
      rr += (y[i] - fitted[i]) * (y[i] - fitted[i]);
      ff += fitted[i] * fitted[i];
    }
    accuracy->tan_theta = (double)sqrtl(rr / ff);
  }
  status = condition_f64(X, &accuracy->condition_number);
  if (status != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < p; ++j) Xe[i * p + j] = datamunge_cmat_f64_get(X, i, j);
  datamunge_linalg_equilibrate_columns_f64(datamunge_mat_f64_of(Xe, rows, p));
  status = condition_f64(datamunge_cmat_f64_of(Xe, rows, p), &accuracy->equilibrated_condition_number);
  if (status != DATAMUNGE_OK) goto done;
  {
    static const datamunge_linalg_LeastSquaresMethod methods[3] = {DATAMUNGE_LINALG_LEAST_SQUARES_NORMAL_EQUATIONS,
                                                                   DATAMUNGE_LINALG_LEAST_SQUARES_HOUSEHOLDER_QR,
                                                                   DATAMUNGE_LINALG_LEAST_SQUARES_SVD};
    double* errors[3] = {&accuracy->normal_equations_error, &accuracy->qr_error, &accuracy->svd_error};
    for (int m = 0; m < 3; ++m) {
      double norm = 0;
      size_t rank = 0;
      status = datamunge_linalg_least_squares_f64(X, datamunge_cvec_f64_of(y, n), methods[m], coef, resid, &norm, &rank);
      if (status == DATAMUNGE_RUNTIME_ERROR) {
        *errors[m] = (double)NAN;
        status = DATAMUNGE_OK;
        continue;
      }
      if (status != DATAMUNGE_OK) goto done;
      status = datamunge_linalg_relative_error_f64(coef, p, reference, p, errors[m]);
      if (status != DATAMUNGE_OK) goto done;
    }
  }
done:
  datamunge_free(XL);
  datamunge_free(yl);
  datamunge_free(U);
  datamunge_free(V);
  datamunge_free(s);
  datamunge_free(ref);
  datamunge_free(fitted);
  datamunge_free(Xe);
  datamunge_free(coef);
  datamunge_free(resid);
  return status;
}
