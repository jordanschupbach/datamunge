/** @file distributions.h
 *  @brief Densities, distribution functions and quantiles of the common univariate
 *         distributions, plus the special functions behind them (incomplete beta and gamma,
 *         digamma, trigamma).
 *
 *  Every checked function returns a datamunge_status and writes its result through the last
 *  argument; invalid parameters give DATAMUNGE_INVALID_ARGUMENT with the message of the C++
 *  function (e.g. "normal_pdf: sd must be > 0", "beta_quantile: probability must be in [0, 1]").
 *  Unchecked helpers return their value directly.
 *
 *  C++: datamunge/random/distributions.hpp (same names in dm::random, throwing
 *  std::invalid_argument).
 */
#ifndef DATAMUNGE_RANDOM_DISTRIBUTIONS_H
#define DATAMUNGE_RANDOM_DISTRIBUTIONS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/* ------------------------------------------------------------------ validation */

/** @brief "<fn>: probability must be in [0, 1]" unless 0 <= p <= 1. */
DATAMUNGE_C_API datamunge_status datamunge_random_require_probability(double p, const char* fn);
/** @brief "<fn>: <name> must be > 0" unless x > 0. */
DATAMUNGE_C_API datamunge_status datamunge_random_require_positive(double x, const char* fn, const char* name);
/** @brief "<fn>: <name> must be >= 0" unless x >= 0. */
DATAMUNGE_C_API datamunge_status datamunge_random_require_nonnegative(double x, const char* fn, const char* name);

/* ------------------------------------------------------------------ special functions */

/** @brief Acklam's rational approximation of the standard normal quantile (0 < p < 1). */
DATAMUNGE_C_API double datamunge_random_normal_quantile_acklam(double p);
/** @brief Standard normal quantile: Acklam's approximation with one Halley refinement. */
DATAMUNGE_C_API datamunge_status datamunge_random_normal_quantile_unit(double p, double* out);
/** @brief Poisson mass exp(-lambda + k log lambda - lgamma(k + 1)) without validation. */
DATAMUNGE_C_API double datamunge_random_poisson_pdf_nonneg(size_t k, double lambda);
/** @brief log B(a, b). */
DATAMUNGE_C_API double datamunge_random_log_beta(double a, double b);
/** @brief Lentz continued fraction of the incomplete beta function (double precision). */
DATAMUNGE_C_API double datamunge_random_incomplete_beta_cf_f64(double a, double b, double x, int max_iterations);
/** @brief Lentz continued fraction of the incomplete beta function (long double precision). */
DATAMUNGE_C_API long double datamunge_random_incomplete_beta_cf_ld(long double a, long double b, long double x,
                                                                   int max_iterations);
/** @brief Regularized incomplete beta I_x(a, b) (a, b > 0; 0 <= x <= 1). */
DATAMUNGE_C_API datamunge_status datamunge_random_regularized_incomplete_beta(double a, double b, double x,
                                                                             double* out);
/** @brief Series for the regularized lower incomplete gamma P(a, x) (x < a + 1). */
DATAMUNGE_C_API double datamunge_random_incomplete_gamma_series(double a, double x);
/** @brief Continued fraction for the regularized upper incomplete gamma Q(a, x) (x >= a + 1). */
DATAMUNGE_C_API double datamunge_random_incomplete_gamma_cf(double a, double x);
/** @brief Regularized lower incomplete gamma P(a, x) (a > 0, x >= 0). */
DATAMUNGE_C_API datamunge_status datamunge_random_regularized_lower_incomplete_gamma(double a, double x,
                                                                                    double* out);
/** @brief log C(n, k) through lgamma. */
DATAMUNGE_C_API double datamunge_random_log_choose(double n, double k);
/** @brief Digamma psi(x); NaN at the poles 0, -1, -2, ... */
DATAMUNGE_C_API double datamunge_random_digamma(double x);
/** @brief Trigamma psi'(x); +Inf at the poles 0, -1, -2, ... */
DATAMUNGE_C_API double datamunge_random_trigamma(double x);

/** @brief A monotonically increasing distribution function for datamunge_random_invert_cdf. */
typedef datamunge_status (*datamunge_random_CdfFn)(void* context, double x, double* out);

/** @brief Bisection quantile of an increasing CDF: doubles @p lo while cdf(lo) > p and @p hi
 *  while cdf(hi) < p, then bisects (at most 200 steps, relative width 1e-12).
 *  @return DATAMUNGE_OK or the first error of @p cdf. */
DATAMUNGE_C_API datamunge_status datamunge_random_invert_cdf(double p, datamunge_random_CdfFn cdf, void* context,
                                                            double lo, double hi, double* out);

/* ------------------------------------------------------------------ continuous */

#define DATAMUNGE_RANDOM_DIST3(name, ...)                                                                     \
  DATAMUNGE_C_API datamunge_status datamunge_random_##name##_pdf(double x, __VA_ARGS__, double* out);       \
  DATAMUNGE_C_API datamunge_status datamunge_random_##name##_cdf(double x, __VA_ARGS__, double* out);       \
  DATAMUNGE_C_API datamunge_status datamunge_random_##name##_quantile(double p, __VA_ARGS__, double* out);

/** @name Continuous distributions: pdf(x, ...), cdf(x, ...), quantile(p, ...). */
/** @{ */
DATAMUNGE_RANDOM_DIST3(uniform, double a, double b)
DATAMUNGE_RANDOM_DIST3(normal, double mean, double sd)
DATAMUNGE_RANDOM_DIST3(lognormal, double log_mean, double log_sd)
DATAMUNGE_RANDOM_DIST3(exponential, double rate)
DATAMUNGE_RANDOM_DIST3(laplace, double location, double scale)
DATAMUNGE_RANDOM_DIST3(logistic, double location, double scale)
DATAMUNGE_RANDOM_DIST3(cauchy, double location, double scale)
DATAMUNGE_RANDOM_DIST3(weibull, double shape, double scale)
DATAMUNGE_RANDOM_DIST3(rayleigh, double scale)
DATAMUNGE_RANDOM_DIST3(pareto, double shape, double scale)
DATAMUNGE_RANDOM_DIST3(gumbel, double location, double scale)
DATAMUNGE_RANDOM_DIST3(student_t, double df)
DATAMUNGE_RANDOM_DIST3(f, double df1, double df2)
DATAMUNGE_RANDOM_DIST3(beta, double a, double b)
DATAMUNGE_RANDOM_DIST3(chi_squared, double df)
/** @} */

#undef DATAMUNGE_RANDOM_DIST3

/** @brief Chi-squared upper tail 1 - F(x), evaluated without cancellation. */
DATAMUNGE_C_API datamunge_status datamunge_random_chi_squared_survival(double x, double df, double* out);

/** @brief "gamma distribution: shape and scale must be positive and finite" unless both are. */
DATAMUNGE_C_API datamunge_status datamunge_random_check_gamma_parameters(double shape, double scale);
/** @brief d - log1p(d), by its series near zero. */
DATAMUNGE_C_API long double datamunge_random_gamma_divergence(long double d);
/** @brief Regularized gamma tail at x / scale = @p scaled (lower or upper). */
DATAMUNGE_C_API double datamunge_random_gamma_probability(long double scaled, double shape, int lower_tail);
/** @brief Gamma density ("gamma_pdf: x cannot be NaN"). */
DATAMUNGE_C_API datamunge_status datamunge_random_gamma_pdf(double x, double shape, double scale, double* out);
/** @brief Gamma distribution function, lower or upper tail ("gamma_cdf: x cannot be NaN"). */
DATAMUNGE_C_API datamunge_status datamunge_random_gamma_cdf(double x, double shape, double scale, int lower_tail,
                                                           double* out);
/** @brief Gamma quantile of a lower- or upper-tail probability (log-scale bisection). */
DATAMUNGE_C_API datamunge_status datamunge_random_gamma_quantile(double probability, double shape, double scale,
                                                                int lower_tail, double* out);

/* ------------------------------------------------------------------ discrete */

/** @name Discrete distributions. */
/** @{ */
DATAMUNGE_C_API datamunge_status datamunge_random_bernoulli_pdf(int k, double p, double* out);
DATAMUNGE_C_API datamunge_status datamunge_random_bernoulli_cdf(int k, double p, double* out);
DATAMUNGE_C_API datamunge_status datamunge_random_bernoulli_quantile(double q, double p, int* out);
DATAMUNGE_C_API datamunge_status datamunge_random_geometric_pdf(size_t k, double p, double* out);
DATAMUNGE_C_API datamunge_status datamunge_random_geometric_cdf(size_t k, double p, double* out);
DATAMUNGE_C_API datamunge_status datamunge_random_geometric_quantile(double q, double p, size_t* out);
DATAMUNGE_C_API datamunge_status datamunge_random_poisson_pdf(size_t k, double lambda, double* out);
DATAMUNGE_C_API datamunge_status datamunge_random_poisson_cdf(size_t k, double lambda, double* out);
DATAMUNGE_C_API datamunge_status datamunge_random_poisson_quantile(double q, double lambda, size_t* out);
DATAMUNGE_C_API datamunge_status datamunge_random_binomial_pdf(size_t k, size_t n, double p, double* out);
DATAMUNGE_C_API datamunge_status datamunge_random_binomial_cdf(size_t k, size_t n, double p, double* out);
DATAMUNGE_C_API datamunge_status datamunge_random_binomial_quantile(double probability, size_t n, double p,
                                                                   size_t* out);
/** @brief Hypergeometric mass (0 for invalid counts). */
DATAMUNGE_C_API double datamunge_random_hypergeometric_pdf(size_t k, size_t population, size_t successes, size_t n);
/** @brief Hypergeometric distribution function (0 for invalid counts). */
DATAMUNGE_C_API double datamunge_random_hypergeometric_cdf(size_t k, size_t population, size_t successes, size_t n);
/** @brief Hypergeometric quantile ("hypergeometric_quantile: invalid population counts"). */
DATAMUNGE_C_API datamunge_status datamunge_random_hypergeometric_quantile(double probability, size_t population,
                                                                         size_t successes, size_t n, size_t* out);
/** @} */

/** @name Poisson binomial over a caller-owned mass array (C++: PoissonBinomial). */
/** @{ */
/** @brief Convolves the trials into @p mass (room for size + 1 values): mass[i] is proportional
 *  to P(count = minimum + i); trials with p == 1 raise @p minimum, p == 0 trials are skipped.
 *  @return DATAMUNGE_OK or "PoissonBinomial: probability must be in [0, 1]". */
DATAMUNGE_C_API datamunge_status datamunge_random_poisson_binomial_init(const double* probabilities, size_t size,
                                                                       long double* mass, size_t* mass_size,
                                                                       size_t* minimum, long double* total);
/** @brief P(count = k). */
DATAMUNGE_C_API double datamunge_random_poisson_binomial_pmf(const long double* mass, size_t mass_size,
                                                             size_t minimum, long double total, size_t k);
/** @brief P(count <= k) (lower_tail) or P(count > k). */
DATAMUNGE_C_API double datamunge_random_poisson_binomial_cdf(const long double* mass, size_t mass_size,
                                                             size_t minimum, long double total, size_t k,
                                                             int lower_tail);
/** @brief Smallest k with P(count <= k) >= probability ("PoissonBinomial::quantile: probability
 *  must be in [0, 1]"). */
DATAMUNGE_C_API datamunge_status datamunge_random_poisson_binomial_quantile(const long double* mass, size_t mass_size,
                                                                           size_t minimum, long double total,
                                                                           double probability, size_t* out);
/** @} */

DATAMUNGE_C_END

#endif /* DATAMUNGE_RANDOM_DISTRIBUTIONS_H */
