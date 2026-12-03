/** @file noncentral_distributions.h
 *  @brief Noncentral t, chi-square and F distribution functions, quantiles and noncentrality
 *         inversion.
 *
 *  Each function writes its result through @p out and returns DATAMUNGE_OK or
 *  DATAMUNGE_INVALID_ARGUMENT with the message of the C++ function. `lower_tail` selects
 *  P(X <= x) (nonzero) or P(X > x) (zero). C++: datamunge/random/noncentral_distributions.hpp.
 */
#ifndef DATAMUNGE_RANDOM_NONCENTRAL_DISTRIBUTIONS_H
#define DATAMUNGE_RANDOM_NONCENTRAL_DISTRIBUTIONS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>

DATAMUNGE_C_BEGIN

/** @brief Noncentral t distribution function. */
DATAMUNGE_C_API datamunge_status datamunge_random_noncentral_t_cdf(double x, double df, double noncentrality,
                                                                  int lower_tail, double* out);
/** @brief Noncentral t quantile. */
DATAMUNGE_C_API datamunge_status datamunge_random_noncentral_t_quantile(double probability, double df,
                                                                       double noncentrality, int lower_tail,
                                                                       double* out);
/** @brief Noncentrality giving tail probability @p probability at cutoff @p x. */
DATAMUNGE_C_API datamunge_status datamunge_random_noncentral_t_noncentrality(double probability, double x, double df,
                                                                            int lower_tail, double* out);
/** @brief Noncentral chi-square distribution function. */
DATAMUNGE_C_API datamunge_status datamunge_random_noncentral_chi_square_cdf(double x, double df, double noncentrality,
                                                                           int lower_tail, double* out);
/** @brief Noncentral chi-square quantile. */
DATAMUNGE_C_API datamunge_status datamunge_random_noncentral_chi_square_quantile(double probability, double df,
                                                                                double noncentrality,
                                                                                int lower_tail, double* out);
/** @brief Noncentrality giving tail probability @p probability at cutoff @p x. */
DATAMUNGE_C_API datamunge_status datamunge_random_noncentral_chi_square_noncentrality(double probability, double x,
                                                                                     double df, int lower_tail,
                                                                                     double* out);
/** @brief Noncentral F distribution function. */
DATAMUNGE_C_API datamunge_status datamunge_random_noncentral_f_cdf(double x, double numerator_df,
                                                                  double denominator_df, double noncentrality,
                                                                  int lower_tail, double* out);
/** @brief Noncentral F quantile. */
DATAMUNGE_C_API datamunge_status datamunge_random_noncentral_f_quantile(double probability, double numerator_df,
                                                                       double denominator_df, double noncentrality,
                                                                       int lower_tail, double* out);
/** @brief Noncentrality giving tail probability @p probability at cutoff @p x. */
DATAMUNGE_C_API datamunge_status datamunge_random_noncentral_f_noncentrality(double probability, double x,
                                                                            double numerator_df,
                                                                            double denominator_df, int lower_tail,
                                                                            double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_RANDOM_NONCENTRAL_DISTRIBUTIONS_H */
