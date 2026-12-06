/** @file randomized_smoothing.c
 *  @brief Clopper-Pearson certificate and one-sided Gaussian radius. */
#include <datamunge/nn/randomized_smoothing.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <stdint.h>

datamunge_status datamunge_nn_gaussian_smoothing_certificate(
    const size_t* selection, const size_t* estimation, size_t classes,
    double sigma, double alpha, datamunge_nn_GaussianSmoothingCertificate* out) {
  if (!selection || !estimation || !out || classes < 2 || classes > SIZE_MAX / sizeof(size_t) ||
      !(sigma > 0.0 && isfinite(sigma)) || !(alpha > 0.0 && alpha < 1.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "Gaussian smoothing requires matching class counts, positive sigma and valid confidence");

  size_t candidate = 0, draws = 0;
  for (size_t i = 0; i < classes; ++i) {
    if (selection[candidate] < selection[i]) candidate = i;
    if (estimation[i] > SIZE_MAX - draws)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gaussian smoothing estimation count overflow");
    draws += estimation[i];
  }
  if (selection[candidate] == 0 || draws == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gaussian smoothing requires votes in both samples");

  const size_t successes = estimation[candidate];
  double lower = 0.0, radius = 0.0;
  if (successes)
    DATAMUNGE_TRY(datamunge_random_beta_quantile(alpha, (double)successes, (double)(draws - successes) + 1.0, &lower));
  if (!(lower <= 0.5)) {
    double left = 0.0, right = 10.0;
    const double tail = 1.0 - lower;
    /* Compare lower-tail probabilities directly to avoid rounding the CDF to one. */
    for (int i = 0; i < 52; ++i) {
      const double midpoint = (left + right) / 2.0;
      double probability;
      DATAMUNGE_TRY(datamunge_random_normal_cdf(-midpoint, 0.0, 1.0, &probability));
      if (probability >= tail) left = midpoint;
      else right = midpoint;
    }
    radius = sigma * left;
  }
  *out = (datamunge_nn_GaussianSmoothingCertificate){candidate, lower, radius};
  return DATAMUNGE_OK;
}
