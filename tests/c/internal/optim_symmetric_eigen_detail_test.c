/** @file optim_symmetric_eigen_detail_test.c
 *  @brief C tests for the private src/datamunge/optim/symmetric_eigen_detail.h. */
#include "../../../src/datamunge/optim/symmetric_eigen_detail.h"

#include "../check.h"

int main(void) {
  /* [[2, 1], [1, 2]] has eigenvalues 1 and 3 with eigenvectors (1, -1)/sqrt2 and (1, 1)/sqrt2. */
  double m[4] = {2, 1, 1, 2}, values[2], vectors[4];
  datamunge_optim_detail_symmetric_eigensystem(m, 2, 1e-30, values, vectors);
  const double lo = values[0] < values[1] ? values[0] : values[1];
  const double hi = values[0] < values[1] ? values[1] : values[0];
  CHECK_NEAR(lo, 1.0, 1e-12);
  CHECK_NEAR(hi, 3.0, 1e-12);
  /* Columns are orthonormal eigenvectors: A v = lambda v on the original matrix. */
  const double a[4] = {2, 1, 1, 2};
  for (int c = 0; c < 2; ++c) {
    const double v0 = vectors[0 * 2 + c], v1 = vectors[1 * 2 + c];
    CHECK_NEAR(v0 * v0 + v1 * v1, 1.0, 1e-12);
    CHECK_NEAR(a[0] * v0 + a[1] * v1, values[c] * v0, 1e-12);
    CHECK_NEAR(a[2] * v0 + a[3] * v1, values[c] * v1, 1e-12);
  }
  /* A diagonal matrix needs no rotation; the floor raises small eigenvalues. */
  double d[9] = {5, 0, 0, 0, -1, 0, 0, 0, 0.5}, dv[3], dvec[9];
  datamunge_optim_detail_symmetric_eigensystem(d, 3, 0.0, dv, dvec);
  CHECK(dv[0] == 5.0 && dv[1] == 0.0 && dv[2] == 0.5);
  for (int i = 0; i < 9; ++i) CHECK(dvec[i] == (i % 4 == 0 ? 1.0 : 0.0));
  datamunge_optim_detail_symmetric_eigensystem(NULL, 0, 0.0, NULL, NULL);
  return check_finish();
}
