/** @file randomized_smoothing_test.c
 *  @brief Class selection, exact lower-tail controls, and invalid vote histograms. */
#include <datamunge/nn/randomized_smoothing.h>
#include <datamunge/random/distributions.h>

#include "../check.h"
#include <stdint.h>

int main(void) {
  const size_t tied[] = {5, 5}, balanced[] = {50, 50};
  const size_t unanimous[] = {100, 0};
  datamunge_nn_GaussianSmoothingCertificate result;
  CHECK_OK(datamunge_nn_gaussian_smoothing_certificate(tied, balanced, 2, 0.16, 0.001, &result));
  CHECK(result.candidate == 0 && result.probability_lower < 0.5 && result.radius == 0.0);
  CHECK_OK(datamunge_nn_gaussian_smoothing_certificate(tied, unanimous, 2, 0.16, 0.001, &result));
  CHECK(result.candidate == 0);
  CHECK_NEAR(result.probability_lower, pow(0.001, 1.0 / 100.0), 1e-12);
  double quantile;
  CHECK_OK(datamunge_random_normal_quantile(result.probability_lower, 0.0, 1.0, &quantile));
  CHECK_NEAR(result.radius, 0.16 * quantile, 1e-12);

  CHECK_OK(datamunge_nn_gaussian_smoothing_certificate(
      (size_t[]){1, 2, 4}, (size_t[]){5, 3, 0}, 3, 2.0, 0.01, &result));
  CHECK(result.candidate == 2 && result.probability_lower == 0.0 && result.radius == 0.0);
  CHECK_STATUS(datamunge_nn_gaussian_smoothing_certificate(tied, balanced, 2, 0.0, 0.001, &result),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_gaussian_smoothing_certificate(tied, balanced, 2, 0.16, 1.0, &result),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_gaussian_smoothing_certificate(tied, (size_t[]){0, 0}, 2, 0.16, 0.001, &result),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Gaussian smoothing requires votes in both samples");
  CHECK_STATUS(datamunge_nn_gaussian_smoothing_certificate(tied, (size_t[]){SIZE_MAX, 1}, 2, 0.16, 0.001, &result),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Gaussian smoothing estimation count overflow");
  CHECK(result.candidate == 2 && result.probability_lower == 0.0 && result.radius == 0.0);
  return check_finish();
}
