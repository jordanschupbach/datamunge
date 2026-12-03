/** @file functional_pca_test.c
 *  @brief C tests of functional principal components. */
#include "../check.h"

#include <datamunge/fda/functional_pca.h>

#include <math.h>

int main(void) {
  const double grid[] = {0, 0.25, 0.5, 0.75, 1};
  double curves[6 * 5], norm = 0, sum = 0;
  const double flat[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  datamunge_fda_FunctionalPCAFit fit = {0};
  size_t i, j;
  for (i = 0; i < 6; ++i)
    for (j = 0; j < 5; ++j) curves[i * 5 + j] = (double)i * grid[j] + 0.01 * (double)((i * 7 + j * 3) % 5);

  CHECK_OK(datamunge_fda_functional_pca(grid, 5, datamunge_cmat_f64_of(curves, 6, 5), 2, &fit));
  CHECK(fit.grid_size == 5 && fit.curve_count == 6 && fit.components == 2);
  CHECK_NEAR(fit.weights[0], 0.125, 1e-15);
  CHECK_NEAR(fit.weights[2], 0.25, 1e-15);
  CHECK_NEAR(fit.mean[4], 2.5 + 0.01 * (2 + 4 + 1 + 3 + 0 + 2) / 6.0, 1e-12);
  CHECK(fit.rank >= 2);
  CHECK(fit.eigenvalues[0] > fit.eigenvalues[1] && fit.eigenvalues[1] > 0);
  CHECK(fit.explained_fraction[0] > 0.95 && fit.explained_fraction[0] <= 1);
  for (j = 0; j < 5; ++j) norm += fit.weights[j] * fit.eigenfunctions[j * 2] * fit.eigenfunctions[j * 2];
  CHECK_NEAR(norm, 1, 1e-12);
  for (i = 0; i < 6; ++i) sum += fit.scores[i * 2];
  CHECK_NEAR(sum, 0, 1e-12);
  datamunge_fda_FunctionalPCAFit_clear(&fit);
  CHECK(fit.mean == NULL);

  CHECK_STATUS(datamunge_fda_functional_pca(grid, 5, datamunge_cmat_f64_of(curves, 6, 5), 6, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "functional PCA: invalid grid, curve dimensions or component count");
  CHECK_STATUS(datamunge_fda_functional_pca(grid, 5, datamunge_cmat_f64_of(flat, 2, 5), 1, &fit),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "functional PCA: too few positive-variance directions");
  curves[3] = NAN;
  CHECK_STATUS(datamunge_fda_functional_pca(grid, 5, datamunge_cmat_f64_of(curves, 6, 5), 1, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "functional PCA: curves must be finite");
  CHECK(fit.mean == NULL);
  datamunge_fda_FunctionalPCAFit_clear(NULL);
  return check_finish();
}
