/** @file qr_algorithm_test.c
 *  @brief C tests for the symmetric QR eigenvalue iteration (qr_algorithm.h). */
#include <datamunge/algorithms/qr_algorithm.h>
#include <datamunge/base/alloc.h>
#include <math.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_QrOptions defaults = {256, 1000, 1e-12, 1000000};
  /* [[2,1],[1,2]] has eigenvalues 1 and 3. */
  const double r0[] = {2, 1}, r1[] = {1, 2};
  const double* rows[] = {r0, r1};
  const size_t widths[] = {2, 2};
  datamunge_algorithms_QrResult r;
  CHECK_OK(datamunge_algorithms_qr_eigenvalues_run(rows, widths, 2, &defaults, &r));
  CHECK(r.n == 2 && r.deflations == 2 && r.iterations >= 1);
  CHECK_NEAR(r.eigenvalues[0], 1.0, 1e-12);
  CHECK_NEAR(r.eigenvalues[1], 3.0, 1e-12);
  CHECK(r.matrix[1] == 0.0 && r.matrix[2] == 0.0);
  datamunge_algorithms_QrResult_free(&r);

  /* Diagonal input deflates without steps: two records, both initial deflations. */
  const double d0[] = {1, 0}, d1[] = {0, 3};
  const double* diag[] = {d0, d1};
  CHECK_OK(datamunge_algorithms_qr_eigenvalues_trace(diag, widths, 2, &defaults, &r));
  CHECK(r.iterations == 0 && r.step_count == 2 && r.steps[0].deflated && r.steps[0].active == 2);
  CHECK(r.eigenvalues[0] == 1.0 && r.eigenvalues[1] == 3.0 && r.step_matrices[3] == 3.0);
  datamunge_algorithms_QrResult_free(&r);

  /* Tridiagonal Toeplitz: eigenvalues 2 - 2 cos(j pi / 4), j = 1..3. */
  double* t = NULL;
  CHECK_OK(datamunge_algorithms_qr_tridiagonal(3, 2, -1, 256, &t));
  CHECK(t[0] == 2 && t[1] == -1 && t[2] == 0 && t[3] == -1);
  const double* trows[] = {t, t + 3, t + 6};
  const size_t tw[] = {3, 3, 3};
  double ev[3];
  CHECK_OK(datamunge_algorithms_qr_eigenvalues(trows, tw, 3, 1000, 1e-12, ev));
  CHECK_NEAR(ev[0], 2 - sqrt(2.0), 1e-10);
  CHECK_NEAR(ev[1], 2.0, 1e-10);
  CHECK_NEAR(ev[2], 2 + sqrt(2.0), 1e-10);
  datamunge_free(t);

  const double n0[] = {0, 1}, n1[] = {0, 0};
  const double* ns[] = {n0, n1};
  CHECK_STATUS(datamunge_algorithms_qr_eigenvalues_run(ns, widths, 2, &defaults, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "qr_eigenvalues: nonsymmetric input");
  CHECK_STATUS(datamunge_algorithms_qr_eigenvalues(rows, widths, 2, -1, 1e-12, ev), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "qr_eigenvalues: negative iteration budget");
  CHECK_STATUS(datamunge_algorithms_qr_eigenvalues(rows, widths, 2, 0, 1e-12, ev), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "qr_eigenvalues: no convergence within block budget");
  const datamunge_algorithms_QrOptions small = {1, 1000, 1e-12, 0};
  CHECK_STATUS(datamunge_algorithms_qr_eigenvalues_run(rows, widths, 2, &small, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "qr_eigenvalues: order policy");
  const datamunge_algorithms_QrOptions hist = {256, 1000, 1e-12, 9};
  CHECK_STATUS(datamunge_algorithms_qr_eigenvalues_trace(diag, widths, 2, &hist, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "qr_eigenvalues: history policy");
  CHECK(r.steps == NULL);
  CHECK_STATUS(datamunge_algorithms_qr_tridiagonal(2, NAN, 0, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_algorithms_qr_eigenvalues_run(NULL, NULL, 0, &defaults, &r));
  CHECK(r.n == 0);
  datamunge_algorithms_QrResult_free(&r);
  return check_finish();
}
