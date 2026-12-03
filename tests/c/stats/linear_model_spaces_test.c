/** @file linear_model_spaces_test.c
 *  @brief C tests for the private linear model bases (linear_model_spaces.h). */
#include "../../../src/datamunge/stats/linear_model_spaces.h"

#include "../check.h"

#include <math.h>

int main(void) {
  const datamunge_text m = datamunge_text_of("anova");
  /* Columns (1,1,1,1) and (1,2,3,4): orthonormal basis of rank 2. */
  const double x[8] = {1, 1, 1, 2, 1, 3, 1, 4};
  long double basis[8];
  CHECK_OK(datamunge_stats_orthonormal_design(datamunge_cmat_f64_of(x, 4, 2), m, datamunge_mat_ld_of(basis, 4, 2)));
  for (int a = 0; a < 2; ++a)
    for (int b = 0; b < 2; ++b) {
      long double s = 0;
      for (int i = 0; i < 4; ++i) s += basis[i * 2 + a] * basis[i * 2 + b];
      CHECK_NEAR((double)s, a == b ? 1.0 : 0.0, 1e-15);
    }
  /* Intercept-only reduced model is nested. */
  const double one[4] = {1, 1, 1, 1};
  long double rb[4], coord[2];
  CHECK_OK(datamunge_stats_orthonormal_design(datamunge_cmat_f64_of(one, 4, 1), m, datamunge_mat_ld_of(rb, 4, 1)));
  CHECK_NEAR(fabs((double)rb[0]), 0.5, 1e-15);
  CHECK_OK(datamunge_stats_nested_coordinates(datamunge_cmat_ld_of(basis, 4, 2), datamunge_cmat_ld_of(rb, 4, 1), m,
                                              datamunge_mat_ld_of(coord, 2, 1)));
  CHECK_NEAR((double)(coord[0] * coord[0] + coord[1] * coord[1]), 1.0, 1e-15);
  /* (1,-1,1,-1) is not in the span. */
  const double alt[4] = {1, -1, 1, -1};
  CHECK_OK(datamunge_stats_orthonormal_design(datamunge_cmat_f64_of(alt, 4, 1), m, datamunge_mat_ld_of(rb, 4, 1)));
  CHECK_STATUS(datamunge_stats_nested_coordinates(datamunge_cmat_ld_of(basis, 4, 2), datamunge_cmat_ld_of(rb, 4, 1), m,
                                                  datamunge_mat_ld_of(coord, 2, 1)),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "anova: reduced design must be nested in the full design");
  CHECK_STATUS(datamunge_stats_nested_coordinates(datamunge_cmat_ld_of(basis, 4, 2), datamunge_cmat_ld_of(rb, 3, 1), m,
                                                  datamunge_mat_ld_of(coord, 2, 1)),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DenseMatrix::operator*: cols != rhs.rows");
  /* Errors. */
  const double zero[8] = {1, 0, 1, 0, 1, 0, 1, 0};
  CHECK_STATUS(datamunge_stats_orthonormal_design(datamunge_cmat_f64_of(zero, 4, 2), m, datamunge_mat_ld_of(basis, 4, 2)),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "anova: zero design column");
  const double aliased[8] = {1, 2, 2, 4, 3, 6, 4, 8};
  CHECK_STATUS(datamunge_stats_orthonormal_design(datamunge_cmat_f64_of(aliased, 4, 2), m, datamunge_mat_ld_of(basis, 4, 2)),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "anova: aliased design");
  CHECK_OK(datamunge_stats_orthonormal_design(datamunge_cmat_f64_of(x, 4, 0), m, datamunge_mat_ld_of(basis, 4, 0)));
  return check_finish();
}
