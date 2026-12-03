/** @file lanczos_analysis_test.c
 *  @brief The C Ritz diagnostics: demo fixture, an exact diagonal case and error codes. */
#include <datamunge/algorithms/lanczos_analysis.h>
#include <math.h>

#include "../check.h"

int main(void) {
  static double demo[900];
  datamunge_algorithms_lanczos_demo_matrix(demo);
  int symmetric = 1, bounded = 1;
  for (int i = 0; i < 30; ++i)
    for (int j = 0; j < 30; ++j) {
      symmetric &= demo[i * 30 + j] == demo[j * 30 + i];
      bounded &= demo[i * 30 + j] >= -1 && demo[i * 30 + j] < 1;
    }
  CHECK(symmetric && bounded);

  /* A = diag(2, 3) with the exact two-step Lanczos basis e1, e2 (alpha = 2, 3; beta = 0). */
  const double r0[] = {2, 0}, r1[] = {0, 3};
  const double* a[] = {r0, r1};
  const size_t as[] = {2, 2};
  const double v0[] = {1, 0}, v1[] = {0, 1};
  const double* v[] = {v0, v1};
  const double alpha[] = {2, 3}, beta[] = {0};
  datamunge_algorithms_LanczosRitzAnalysis out;
  CHECK_OK(datamunge_algorithms_lanczos_ritz_analysis(a, as, 2, v, as, 2, alpha, 2, beta, 1, 0, &out));
  CHECK(out.modes == 2 && out.values[0] == 3 && out.values[1] == 2);
  CHECK(out.residual_norms[0] == 0 && out.residual_norms[1] == 0);
  CHECK(out.vector_norms[0] == 1 && out.orthogonality_error == 0 && out.projection_error == 0);
  CHECK(fabs(out.vectors[0 * 2 + 1]) == 1); /* the theta = 3 Ritz vector is +-e2 */
  CHECK(out.tridiagonal[0] == 2 && out.tridiagonal[1] == 0 && out.tridiagonal[3] == 3);
  datamunge_algorithms_LanczosRitzAnalysis_free(&out);
  CHECK(out.values == NULL);

  CHECK_STATUS(datamunge_algorithms_lanczos_ritz_analysis(a, as, 2, v, as, 2, alpha, 2, beta, 1, 1, &out),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Ritz mode quota");
  CHECK_STATUS(datamunge_algorithms_lanczos_ritz_analysis(a, as, 2, v, as, 1, alpha, 2, beta, 1, 0, &out),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Ritz result shape");
  const double bad[] = {2, 1};
  const double* abad[] = {bad, r1};
  CHECK_STATUS(datamunge_algorithms_lanczos_ritz_analysis(abad, as, 2, v, as, 2, alpha, 2, beta, 1, 0, &out),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Ritz exact symmetry");
  CHECK_OK(datamunge_algorithms_lanczos_ritz_analysis(a, as, 2, v, as, 0, alpha, 0, beta, 0, 0, &out));
  CHECK(out.modes == 0);
  return check_finish();
}
