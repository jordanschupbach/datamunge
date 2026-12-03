/** @file kernels.h
 *  @brief Private long double kernels shared by the count, beta, noncentral and simplex
 *         distributions (and by stats regressions): Stirling remainders, beta deviances and
 *         kernels, count log masses, the noncentral-t radial integral and the Marsaglia–Tsang
 *         gamma draw. Library-internal, not installed.
 *
 *  C++ wrappers with the historical names live in beta_kernels.hpp, count_likelihood.hpp,
 *  noncentral_t_kernels.hpp and gamma_sampling.hpp next to this file.
 */
#ifndef DATAMUNGE_RANDOM_KERNELS_H
#define DATAMUNGE_RANDOM_KERNELS_H

#include <datamunge/base/status.h>
#include <datamunge/random/random.h>
#include <float.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief std::midpoint for long double (libstdc++'s overflow/underflow-safe formula). */
static inline long double datamunge_midpointl(long double a, long double b) {
  const long double lo = LDBL_MIN * 2, hi = LDBL_MAX / 2;
  const long double abs_a = a < 0 ? -a : a, abs_b = b < 0 ? -b : b;
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief std::lerp for long double (exact at the ends, monotonic, bounded). */
static inline long double datamunge_lerpl(long double a, long double b, long double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const long double x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/** @brief Stirling series remainder of log Gamma(x) (x >= 16). */
long double datamunge_random_stirling_remainder(long double x);
/** @brief log Gamma(x + delta) - log Gamma(x), without cancellation for large x. */
long double datamunge_random_gamma_increment(long double x, long double delta);
/** @brief log B(a, b) through gamma_increment. */
long double datamunge_random_count_log_beta(long double a, long double b);
/** @brief Beta deviance at a cutoff with success odds @p odds and the given crossing. */
long double datamunge_random_beta_deviance(long double a, long double b, long double odds, long double crossing);
/** @brief Log beta kernel of the saddle-point form. */
long double datamunge_random_beta_kernel_log(long double a, long double b, long double deviance);
/** @brief 2 (d - log1p d) / d^2 - 1, by series near zero. */
long double datamunge_random_relative_deviance_correction(long double d);
/** @brief Normal-approximation beta tail for very large shapes. */
long double datamunge_random_large_beta_tail(long double a, long double b, long double crossing, long double deviance,
                                             int lower_tail);
/** @brief Log mass of a negative binomial with the given mean, shape and odds. */
long double datamunge_random_negative_binomial_log_mass(size_t k, long double mean, long double a, long double odds);
/** @brief Log Poisson mass with log mean @p eta. */
long double datamunge_random_poisson_log_mass(long double count, long double eta, long double mean);

/** @brief log Phi(z), with an asymptotic expansion in the far lower tail. */
long double datamunge_random_noncentral_t_log_normal(long double z);
/** @brief log(Phi(hi) - Phi(lo)) for hi - lo = width = exp(log_width). */
long double datamunge_random_normal_interval_log(long double lo, long double hi, long double width,
                                                 long double log_width);
/** @brief exp(x) - 1 - x, by series near zero. */
long double datamunge_random_exponential_deviance(long double x);
/** @brief Noncentral t tail at a positive cutoff, by adaptive integration over the log radius. */
long double datamunge_random_noncentral_t_integrated_tail(long double x, long double df, long double delta,
                                                          int lower);

/** @brief A uniform01 draw that is never zero. */
datamunge_status datamunge_random_positive_uniform(datamunge_random_Source* source, long double* out);
/** @brief log_scale * log(Gamma(shape) draw) (Marsaglia–Tsang, boosted below shape 1). */
datamunge_status datamunge_random_gamma_draw_log(datamunge_random_Source* source, long double shape,
                                                 long double log_scale, long double* out);

#ifdef __cplusplus
}
#endif

#endif /* DATAMUNGE_RANDOM_KERNELS_H */
