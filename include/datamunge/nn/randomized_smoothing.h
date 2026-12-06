/** @file randomized_smoothing.h
 *  @brief Pointwise Gaussian classifier certificates. C++: randomized_smoothing.hpp. */
#ifndef DATAMUNGE_NN_RANDOMIZED_SMOOTHING_H
#define DATAMUNGE_NN_RANDOMIZED_SMOOTHING_H

#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Confidence bound and certified radius for the selected class.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_GaussianSmoothingCertificate certificate = {0};
 *  @endcode
 *  @see datamunge_nn_gaussian_smoothing_certificate() */
typedef struct datamunge_nn_GaussianSmoothingCertificate {
  size_t candidate;         /**< Zero-based class chosen by the selection votes. */
  double probability_lower; /**< One-sided Clopper-Pearson lower probability bound. */
  double radius;            /**< Certified open-ball L2 radius, zero when abstaining. */
} datamunge_nn_GaussianSmoothingCertificate;

/** @brief Certify a class and L2 radius from independent Gaussian vote histograms.
 *  Both histograms use the same class order and describe predictions of one
 *  input perturbed by independent isotropic Gaussian draws. Selection ties go
 *  to the first class. The result abstains when the lower bound is at most 0.5.
 *  @param selection Class votes from the selection draws.
 *  @param estimation Class votes from the independent estimation draws.
 *  @param classes Number of classes in each histogram, at least two.
 *  @param sigma Positive finite standard deviation of the noise.
 *  @param alpha Pointwise failure probability, strictly between zero and one.
 *  @param out Receives the certificate on success.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid parameters,
 *          missing votes or an unrepresentable sum of estimation votes.
 *  @par Example
 *  @code{.c}
 *  const size_t selection[] = {8, 2}, estimation[] = {100, 0};
 *  datamunge_nn_GaussianSmoothingCertificate result;
 *  datamunge_nn_gaussian_smoothing_certificate(selection, estimation, 2, 0.16, 0.001, &result);
 *  @endcode
 *  @par Reference
 *  Cohen, Rosenfeld and Kolter (2019), Certified Adversarial Robustness via
 *  Randomized Smoothing, https://proceedings.mlr.press/v97/cohen19c.html .
 *  @see datamunge_random_beta_quantile() */
DATAMUNGE_C_API datamunge_status datamunge_nn_gaussian_smoothing_certificate(
    const size_t* selection, const size_t* estimation, size_t classes,
    double sigma, double alpha, datamunge_nn_GaussianSmoothingCertificate* out);

DATAMUNGE_C_END
#endif
