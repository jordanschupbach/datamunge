/** @file lanczos_iteration_test.c
 *  @brief C tests for dense Lanczos iteration. */
#include <datamunge/algorithms/lanczos_iteration.h>
#include <math.h>
#include "../check.h"

int main(void) {
  const double a[] = {2, 1, 0, 1, 2, 1, 0, 1, 2};
  const double b[] = {1, 0, 0};
  datamunge_algorithms_LanczosResult r;
  CHECK_OK(datamunge_algorithms_lanczos_iteration(a, 3, b, 3, 3, &r));
  CHECK(r.alpha_size == 3 && r.basis_count == 3 && r.dimension == 3 && r.beta_size == 2);
  CHECK(r.alpha[0] == 2.0 && r.beta[0] == 1.0);
  /* trace of T equals trace of A */
  CHECK_NEAR(r.alpha[0] + r.alpha[1] + r.alpha[2], 6.0, 1e-12);
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < 3; ++j) {
      double d = 0;
      for (size_t k = 0; k < 3; ++k) d += r.basis[i * 3 + k] * r.basis[j * 3 + k];
      CHECK_NEAR(d, i == j ? 1.0 : 0.0, 1e-12);
    }
  datamunge_algorithms_LanczosResult_free(&r);
  CHECK(r.alpha == NULL);

  datamunge_algorithms_LanczosTrace t;
  CHECK_OK(datamunge_algorithms_lanczos_trace(a, 3, b, 3, 5, 0, &t));
  CHECK(t.stop == DATAMUNGE_ALGORITHMS_LANCZOS_DIMENSION_LIMIT || t.stop == DATAMUNGE_ALGORITHMS_LANCZOS_INVARIANT_SUBSPACE);
  CHECK(t.initial_norm == 1.0 && t.step_count == 3 && t.projection_count == 6 && t.work.matvecs == 3);
  CHECK(t.work.matrix_products == 27 && t.step_vectors[0] == 2.0 && t.step_vectors[1] == 1.0);
  CHECK(t.captured_entries == 9 + 3 + 3 * 10 + 6);
  datamunge_algorithms_LanczosTrace_free(&t);
  CHECK_OK(datamunge_algorithms_lanczos_trace(a, 3, b, 3, 1, 0, &t));
  CHECK(t.stop == DATAMUNGE_ALGORITHMS_LANCZOS_STEP_LIMIT && t.result.beta_size == 0 && t.result.basis_count == 1);
  datamunge_algorithms_LanczosTrace_free(&t);
  const double z[] = {0, 0, 0};
  CHECK_OK(datamunge_algorithms_lanczos_trace(a, 3, z, 3, 2, 0, &t));
  CHECK(t.stop == DATAMUNGE_ALGORITHMS_LANCZOS_ZERO_START && t.result.basis_count == 0);
  datamunge_algorithms_LanczosTrace_free(&t);
  CHECK_OK(datamunge_algorithms_lanczos_trace(NULL, 0, NULL, 0, 2, 0, &t));
  CHECK(t.stop == DATAMUNGE_ALGORITHMS_LANCZOS_EMPTY);
  datamunge_algorithms_LanczosTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_lanczos_trace(a, 3, b, 3, 3, 20, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Lanczos trace quota");

  CHECK_STATUS(datamunge_algorithms_lanczos_iteration(a, 3, b, 2, 3, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Lanczos steps/shape");
  CHECK_STATUS(datamunge_algorithms_lanczos_iteration(a, 3, b, 3, -1, &r), DATAMUNGE_INVALID_ARGUMENT);
  const double asym[] = {1, 2, 3, 1};
  CHECK_STATUS(datamunge_algorithms_lanczos_iteration(asym, 2, b, 2, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Lanczos exact symmetry required");
  const double nan_b[] = {NAN, 0};
  const double sym[] = {1, 0, 0, 1};
  CHECK_STATUS(datamunge_algorithms_lanczos_iteration(sym, 2, nan_b, 2, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Lanczos finite start");
  const double huge[] = {1e308, 1e308};
  CHECK_STATUS(datamunge_algorithms_lanczos_iteration(sym, 2, huge, 2, 1, &r), DATAMUNGE_OK);
  datamunge_algorithms_LanczosResult_free(&r);
  datamunge_algorithms_LanczosResult_free(NULL);
  datamunge_algorithms_LanczosTrace_free(NULL);
  return check_finish();
}
