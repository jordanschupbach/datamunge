/** @file bspline_test.c
 *  @brief C tests for B-spline bases. */
#include <datamunge/base/alloc.h>
#include <datamunge/fda/bspline.h>
#include "../check.h"

int main(void) {
  double* knots = NULL;
  size_t n = 0, size = 0;
  CHECK_OK(datamunge_fda_bspline_open_uniform_knots(2, 5, 0.0, 1.0, &knots, &n));
  CHECK(n == 8 && knots[0] == 0 && knots[2] == 0 && knots[3] == 1.0 / 3 && knots[7] == 1);
  CHECK_OK(datamunge_fda_bspline_basis_check(2, knots, n, &size));
  CHECK(size == 5);
  datamunge_fda_BSplineBasisView b = {2, knots, n, size};
  CHECK(datamunge_fda_bspline_basis_find_span(&b, 0.0) == 2);
  CHECK(datamunge_fda_bspline_basis_find_span(&b, 0.5) == 3);
  CHECK(datamunge_fda_bspline_basis_find_span(&b, 1.0) == 4);
  size_t idx[3];
  double val[3];
  size_t c = 0;
  CHECK_OK(datamunge_fda_bspline_basis_evaluate_point(&b, 0.5, idx, val, &c));
  CHECK(c == 3 && idx[0] == 1 && idx[2] == 3);
  CHECK_NEAR(val[0] + val[1] + val[2], 1.0, 1e-15);
  CHECK_OK(datamunge_fda_bspline_basis_evaluate_point(&b, 0.0, idx, val, &c));
  CHECK(c == 1 && idx[0] == 0 && val[0] == 1.0);
  CHECK_OK(datamunge_fda_bspline_basis_evaluate_point(&b, 1.5, idx, val, &c));
  CHECK(c == 0);

  /* tensor product 2D */
  datamunge_fda_BSplineBasisView bases[2] = {b, b};
  size_t sizes[2] = {5, 5}, strides[2], total = 0;
  CHECK_OK(datamunge_fda_bspline_strides(sizes, 2, strides, &total));
  CHECK(total == 25 && strides[0] == 5 && strides[1] == 1);
  const double p[2] = {0.5, 0.0};
  size_t* ti = NULL;
  double* tv = NULL;
  CHECK_OK(datamunge_fda_bspline_evaluate_point(bases, strides, 2, p, 2, &ti, &tv, &c));
  CHECK(c == 3 && ti[0] == 5 && ti[1] == 10 && ti[2] == 15);
  datamunge_free(ti);
  datamunge_free(tv);
  const double q[2] = {0.5, 2.0};
  CHECK_OK(datamunge_fda_bspline_evaluate_point(bases, strides, 2, q, 2, &ti, &tv, &c));
  CHECK(c == 0 && ti == NULL);
  CHECK_STATUS(datamunge_fda_bspline_evaluate_point(bases, strides, 2, q, 1, &ti, &tv, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_fda_bspline_strides(sizes, 0, strides, &total), DATAMUNGE_INVALID_ARGUMENT);
  size_t big[2] = {(size_t)1 << 40, (size_t)1 << 40};
  CHECK_STATUS(datamunge_fda_bspline_strides(big, 2, strides, &total), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "BSpline: tensor-product basis is too large");

  /* high degree uses heap scratch */
  double* k2 = NULL;
  CHECK_OK(datamunge_fda_bspline_open_uniform_knots(20, 21, 0.0, 1.0, &k2, &n));
  CHECK_OK(datamunge_fda_bspline_basis_check(20, k2, n, &size));
  datamunge_fda_BSplineBasisView h = {20, k2, n, size};
  size_t hi[21];
  double hv[21];
  CHECK_OK(datamunge_fda_bspline_basis_evaluate_point(&h, 0.25, hi, hv, &c));
  double sum = 0;
  for (size_t i = 0; i < c; ++i) sum += hv[i];
  CHECK(c == 21);
  CHECK_NEAR(sum, 1.0, 1e-12);
  datamunge_free(k2);

  const double bad[4] = {0, 1, 0.5, 2};
  CHECK_STATUS(datamunge_fda_bspline_basis_check(0, bad, 4, &size), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BSplineBasis: knot vector must be nondecreasing");
  CHECK_STATUS(datamunge_fda_bspline_basis_check(0, bad, 0, &size), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_fda_bspline_basis_check(3, bad, 4, &size), DATAMUNGE_INVALID_ARGUMENT);
  const double flat[2] = {1, 1};
  CHECK_STATUS(datamunge_fda_bspline_basis_check(0, flat, 2, &size), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BSplineBasis: support interval must have positive width");
  CHECK_STATUS(datamunge_fda_bspline_open_uniform_knots(3, 2, 0, 1, &knots, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_fda_bspline_open_uniform_knots(0, 2, 1, 1, &knots, &n), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_free(knots);
  return check_finish();
}
