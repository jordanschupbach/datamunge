/* C tests for datamunge/linalg/decompositions.h. */
#include "../check.h"

#include <datamunge/linalg/decompositions.h>

static const double spd[9] = {4, 2, 0, 2, 5, 1, 0, 1, 3};

int main(void) {
  const datamunge_cmat_f64 A = datamunge_cmat_f64_of(spd, 3, 3);
  const double b[3] = {1, 2, 3};
  double x[3], y[3];

  /* Cholesky: solve, det, and residual */
  double L[9];
  int ok = 0;
  CHECK_OK(datamunge_linalg_cholesky_f64(A, datamunge_mat_f64_of(L, 3, 3), &ok));
  CHECK(ok);
  CHECK_NEAR(L[0], 2, 0);
  const datamunge_cmat_f64 Lc = datamunge_cmat_f64_of(L, 3, 3);
  CHECK_OK(datamunge_linalg_CholeskyDecomposition_solve_f64(Lc, ok, datamunge_cvec_f64_of(b, 3), datamunge_vec_f64_of(x, 3)));
  for (int i = 0; i < 3; ++i) CHECK_NEAR(spd[3 * i] * x[0] + spd[3 * i + 1] * x[1] + spd[3 * i + 2] * x[2], b[i], 1e-12);
  CHECK_NEAR(datamunge_linalg_CholeskyDecomposition_det_f64(Lc, ok), 44, 1e-12);
  CHECK_STATUS(datamunge_linalg_CholeskyDecomposition_solve_f64(Lc, 0, datamunge_cvec_f64_of(b, 3), datamunge_vec_f64_of(x, 3)),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "CholeskyDecomposition::solve: matrix was not SPD");
  CHECK_STATUS(datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(spd, 3, 2), datamunge_mat_f64_of(L, 3, 3), &ok),
               DATAMUNGE_INVALID_ARGUMENT);

  /* LU agrees with Cholesky */
  double lu[9];
  size_t piv[3];
  int singular = 1;
  for (int i = 0; i < 9; ++i) lu[i] = spd[i];
  CHECK_OK(datamunge_linalg_lu_f64(datamunge_mat_f64_of(lu, 3, 3), piv, &singular));
  CHECK(!singular);
  const datamunge_cmat_f64 LUc = datamunge_cmat_f64_of(lu, 3, 3);
  CHECK_OK(datamunge_linalg_LUDecomposition_solve_f64(LUc, piv, singular, datamunge_cvec_f64_of(b, 3), datamunge_vec_f64_of(y, 3)));
  for (int i = 0; i < 3; ++i) CHECK_NEAR(x[i], y[i], 1e-12);
  double det = 0;
  CHECK_OK(datamunge_linalg_LUDecomposition_det_f64(LUc, piv, &det));
  CHECK_NEAR(det, 44, 1e-12);

  /* QR least squares on a strided (transposed) view */
  double Q[9], R[9];
  datamunge_cmat_f64 At = A;
  At.row_stride = 1;
  At.col_stride = 3;
  CHECK_OK(datamunge_linalg_qr_f64(At, datamunge_mat_f64_of(Q, 3, 3), datamunge_mat_f64_of(R, 3, 3)));
  CHECK_OK(datamunge_linalg_QRDecomposition_solve_f64(datamunge_cmat_f64_of(Q, 3, 3), datamunge_cmat_f64_of(R, 3, 3),
                                                      datamunge_cvec_f64_of(b, 3), datamunge_vec_f64_of(y, 3)));
  for (int i = 0; i < 3; ++i) CHECK_NEAR(x[i], y[i], 1e-12); /* A is symmetric */

  /* SVD of a wide matrix and the eigenvalues of A */
  const double w[6] = {3, 0, 0, 0, 2, 0};
  double U[4], s[2], V[6];
  datamunge_linalg_SVDInfo info;
  CHECK_OK(datamunge_linalg_svd_f64(datamunge_cmat_f64_of(w, 2, 3), 0, 60, datamunge_mat_f64_of(U, 2, 2), s,
                                    datamunge_mat_f64_of(V, 3, 2), &info));
  CHECK(info.converged);
  CHECK_NEAR(s[0], 3, 1e-15);
  CHECK_NEAR(s[1], 2, 1e-15);
  CHECK(datamunge_linalg_SVDDecomposition_rank_f64(s, 2, 2, 3, -1) == 2);
  CHECK_NEAR(datamunge_linalg_SVDDecomposition_condition_number_f64(s, 2), 1.5, 1e-15);

  double values[3], vectors[9], jvalues[3], jvectors[9];
  CHECK_OK(datamunge_linalg_symmetric_eigen_f64(A, values, datamunge_mat_f64_of(vectors, 3, 3)));
  CHECK_OK(datamunge_linalg_jacobi_eigen_f64(A, 1e-12, 100, jvalues, datamunge_mat_f64_of(jvectors, 3, 3)));
  CHECK(values[0] >= values[1] && values[1] >= values[2]);
  CHECK_NEAR(values[0] + values[1] + values[2], 12, 1e-12);
  for (int i = 0; i < 3; ++i) CHECK_NEAR(values[i], jvalues[i], 1e-10);
  return check_finish();
}
