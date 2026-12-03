/* C tests for fda/scalar_on_function.h. */
#include <datamunge/fda/scalar_on_function.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  /* Constant curves x_i(t) = c_i on [0, 1] with a linear basis; y = 1 + 2 c exactly. */
  enum { NG = 5, N = 6 };
  double grid[NG] = {0, 0.25, 0.5, 0.75, 1};
  double curves[N * NG];
  double y[N];
  const double c[N] = {-1, -0.5, 0, 0.5, 1, 2};
  double* knots = NULL;
  size_t knot_count = 0, i, j;
  datamunge_fda_BSplineBasisView basis;
  datamunge_fda_ScalarOnFunctionFit fit = {0};
  double pred[N], beta[2], pts[2] = {0.25, NAN};

  for (i = 0; i < N; ++i) {
    for (j = 0; j < NG; ++j) curves[i * NG + j] = c[i];
    y[i] = 1 + 2 * c[i];
  }
  CHECK_OK(datamunge_fda_bspline_open_uniform_knots(1, 3, 0.0, 1.0, &knots, &knot_count));
  basis.degree = 1;
  basis.knots = knots;
  basis.knot_count = knot_count;
  basis.basis_size = 3;

  /* lambda = 0 with first differences: the fit is exact with any coefficient function integrating to 2. */
  CHECK_OK(datamunge_fda_fit_scalar_on_function(grid, NG, datamunge_cmat_f64_of(curves, N, NG), y, N, &basis, 1.0, 1,
                                                &fit));
  CHECK(fit.basis_size == 3 && fit.n == N);
  CHECK_NEAR(fit.intercept, 1.0, 1e-9);
  for (i = 0; i < N; ++i) CHECK_NEAR(fit.residuals[i], 0.0, 1e-9);
  /* The roughness penalty makes beta constant 2. */
  for (j = 0; j < 3; ++j) CHECK_NEAR(fit.coefficients[j], 2.0, 1e-8);
  CHECK_NEAR(fit.roughness, 0.0, 1e-12);
  CHECK_OK(datamunge_fda_scalar_on_function_predict(&basis, grid, NG, fit.intercept, fit.coefficients, 3,
                                                    datamunge_cmat_f64_of(curves, N, NG), pred));
  for (i = 0; i < N; ++i) CHECK_NEAR(pred[i], fit.fitted[i], 0.0);
  CHECK_OK(datamunge_fda_scalar_on_function_coefficient_function(&basis, fit.intercept, fit.coefficients, 3, pts, 1,
                                                                 beta));
  CHECK_NEAR(beta[0], 2.0, 1e-8);
  CHECK_STATUS(datamunge_fda_scalar_on_function_coefficient_function(&basis, fit.intercept, fit.coefficients, 3, pts,
                                                                     2, beta),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "scalar-on-function regression: evaluation points must be finite");
  CHECK_STATUS(datamunge_fda_scalar_on_function_coefficient_function(&basis, fit.intercept, fit.coefficients, 2, pts,
                                                                     1, beta),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "scalar-on-function regression: invalid fitted parameters");
  datamunge_fda_ScalarOnFunctionFit_clear(&fit);

  CHECK_STATUS(datamunge_fda_fit_scalar_on_function(grid, NG, datamunge_cmat_f64_of(curves, N, NG), y, N, &basis,
                                                    -1.0, 1, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "scalar-on-function regression: invalid responses or penalty controls");
  CHECK_STATUS(datamunge_fda_fit_scalar_on_function(grid, NG - 1, datamunge_cmat_f64_of(curves, N, NG), y, N, &basis,
                                                    1.0, 1, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "scalar-on-function regression: invalid curve dimensions or values");
  /* lambda = 0: 6 rows but constant curves make the design rank deficient. */
  CHECK_STATUS(datamunge_fda_fit_scalar_on_function(grid, NG, datamunge_cmat_f64_of(curves, N, NG), y, N, &basis,
                                                    0.0, 1, &fit),
               DATAMUNGE_DOMAIN_ERROR);
  datamunge_free(knots);
  datamunge_fda_ScalarOnFunctionFit_clear(NULL);
  return check_finish();
}
