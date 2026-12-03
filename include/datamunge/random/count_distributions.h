/** @file count_distributions.h
 *  @brief Negative binomial (mean / precision parameterization) and beta-binomial mass,
 *         distribution and quantile functions.
 *
 *  Checked functions write through @p out and return DATAMUNGE_OK or
 *  DATAMUNGE_INVALID_ARGUMENT ("negative binomial: invalid mean or precision", "beta-binomial:
 *  shapes must be positive and finite", or a probability message). C++:
 *  datamunge/random/count_distributions.hpp.
 */
#ifndef DATAMUNGE_RANDOM_COUNT_DISTRIBUTIONS_H
#define DATAMUNGE_RANDOM_COUNT_DISTRIBUTIONS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Negative binomial mass at @p k (mean >= 0, precision > 0). */
DATAMUNGE_C_API datamunge_status datamunge_random_negative_binomial_pmf(size_t k, double mean, double precision,
                                                                       double* out);
/** @brief Negative binomial P(X <= k) (lower_tail) or P(X > k). */
DATAMUNGE_C_API datamunge_status datamunge_random_negative_binomial_cdf(size_t k, double mean, double precision,
                                                                       int lower_tail, double* out);
/** @brief Smallest k with P(X <= k) >= probability. */
DATAMUNGE_C_API datamunge_status datamunge_random_negative_binomial_quantile(double probability, double mean,
                                                                            double precision, size_t* out);
/** @brief Beta-binomial mass at @p k. */
DATAMUNGE_C_API datamunge_status datamunge_random_beta_binomial_pmf(size_t k, size_t trials, double alpha,
                                                                   double beta, double* out);
/** @brief Beta-binomial P(X <= k) (lower_tail) or P(X > k). */
DATAMUNGE_C_API datamunge_status datamunge_random_beta_binomial_cdf(size_t k, size_t trials, double alpha,
                                                                   double beta, int lower_tail, double* out);
/** @brief Smallest k with P(X <= k) >= probability. */
DATAMUNGE_C_API datamunge_status datamunge_random_beta_binomial_quantile(double probability, size_t trials,
                                                                        double alpha, double beta, size_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_RANDOM_COUNT_DISTRIBUTIONS_H */
