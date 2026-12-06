#include <datamunge/algorithms/arnoldi_iteration.h>

#include "../check.h"

static datamunge_status
diagonal(void* context, const double* x, size_t n, double* y, size_t* written) {
  const double* weights = context;
  for (size_t i = 0; i < n; ++i)
    y[i] = weights[i] * x[i];
  *written = n;
  return DATAMUNGE_OK;
}

static datamunge_status
stopped(void* context, const double* x, size_t n, double* y, size_t* written) {
  (void)context;
  (void)x;
  (void)n;
  (void)y;
  (void)written;
  return DATAMUNGE_IO_ERROR;
}

int main(void) {
  double                             diagonal_values[] = {2, 3, 5};
  const double                       start[]           = {1, 1, 0};
  const datamunge_cvec_f64           b                 = datamunge_cvec_f64_of(start, 3);
  datamunge_algorithms_ArnoldiResult run               = {0};
  CHECK_STATUS(
      datamunge_algorithms_arnoldi_iteration(stopped, NULL, b, 3, true, &run), DATAMUNGE_IO_ERROR);
  CHECK(!run.basis && !run.h);
  CHECK_OK(datamunge_algorithms_arnoldi_iteration(diagonal, diagonal_values, b, 3, true, &run));
  CHECK(run.basis_size == 2 && run.h_rows == 3 && run.h_cols == 3 && run.h[7] == 0);

  datamunge_cvec_f64 basis[] = {
      datamunge_cvec_f64_of(run.basis, 3), datamunge_cvec_f64_of(run.basis + 3, 3)};
  datamunge_cvec_f64 h[] = {
      datamunge_cvec_f64_of(run.h, 3),
      datamunge_cvec_f64_of(run.h + 3, 3),
      datamunge_cvec_f64_of(run.h + 6, 3)};
  const datamunge_algorithms_ArnoldiView view = {basis, 2, h, 3};
  double                                 loss, residual;
  CHECK_OK(datamunge_algorithms_arnoldi_orthogonality_loss(view, &loss));
  CHECK_OK(
      datamunge_algorithms_arnoldi_relation_residual(diagonal, diagonal_values, view, &residual));
  CHECK(loss < 1e-14 && residual < 1e-14);
  datamunge_algorithms_RitzPairs pairs = {0};
  CHECK_OK(datamunge_algorithms_ritz_pairs(view, true, NULL, NULL, &pairs));
  CHECK(pairs.count == 2 && pairs.dimension == 3);
  CHECK(fabs(pairs.pairs[0].value.real - 3) < 1e-14 && fabs(pairs.pairs[1].value.real - 2) < 1e-14);
  CHECK(pairs.pairs[0].value.imag == 0 && pairs.pairs[0].residual == 0);
  CHECK(fabs(fabs(pairs.pairs[0].vector[1].real) - 1) < 1e-14);
  datamunge_algorithms_RitzPairs_free(&pairs);
  datamunge_algorithms_ArnoldiResult_free(&run);

  const double             row0[] = {2}, row1[] = {0, 3}, row2[] = {0, 0, 5};
  const datamunge_cvec_f64 rows[] = {
      datamunge_cvec_f64_of(row0, 1),
      datamunge_cvec_f64_of(row1, 2),
      datamunge_cvec_f64_of(row2, 3)};
  CHECK_OK(datamunge_algorithms_arnoldi_dense(rows, 3, b, 3, &run));
  CHECK(run.basis_size == 2 && run.h_rows == 3);
  datamunge_algorithms_ArnoldiResult_free(&run);
  return check_finish();
}
