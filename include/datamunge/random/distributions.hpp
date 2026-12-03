#pragma once
#include <datamunge/base/bridge.hpp>
#include <datamunge/random/distributions.h>
#include <type_traits>

/// @file distributions.hpp
/// @brief Numerical densities, cumulative probabilities and quantiles for probability laws.

#include <algorithm>
#include <cmath>
#include <numbers>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace datamunge::random {

/// @brief Internal numerical kernels and probability parameter checks.
namespace detail {

inline constexpr double pi = 3.14159265358979323846;
inline constexpr double sqrt_two = 1.41421356237309504880;
inline constexpr double inv_sqrt_two_pi = 0.39894228040143267794;

/// @brief Calls a C function writing a T through its last argument; throws on a non-OK status.
template <typename T, typename F>
inline T checked(F&& call) {
  T value{};
  base::check(call(&value));
  return value;
}

inline void require_probability(double p, const char* fn) {
  base::check(datamunge_random_require_probability(p, fn));
}

inline void require_positive(double x, const char* fn, const char* name) {
  base::check(datamunge_random_require_positive(x, fn, name));
}

inline void require_nonnegative(double x, const char* fn, const char* name) {
  base::check(datamunge_random_require_nonnegative(x, fn, name));
}

/// @brief Acklam's rational approximation to the standard normal quantile (relative error about 1e-9).
/// @param p Probability in (0, 1).
/// @return Approximate \f$\Phi^{-1}(p)\f$.
inline double normal_quantile_acklam(double p) {
  return datamunge_random_normal_quantile_acklam(p);
}

/// @brief Standard normal quantile: Acklam's approximation refined by one Halley step.
///
/// The Halley correction \f$x\leftarrow x-u/(1+xu/2)\f$ with \f$u=(\Phi(x)-p)\sqrt{2\pi}e^{x^2/2}\f$
/// (using the smaller tail for accuracy) brings the error to a few units in the last place.
/// @param p Probability in [0, 1].
/// @return \f$\Phi^{-1}(p)\f$, infinite at 0 and 1.
inline double normal_quantile_unit(double p) {
  return detail::checked<double>([&](double* out) { return datamunge_random_normal_quantile_unit(p, out); });
}

inline double poisson_pdf_nonneg(std::size_t k, double lambda) {
  return datamunge_random_poisson_pdf_nonneg(k, lambda);
}

inline double log_beta(double a, double b) {
  return datamunge_random_log_beta(a, b);
}

/// @brief Evaluates the incomplete-beta continued fraction on its lower-tail branch.
/// @tparam Real Floating-point working type.
/// @param a First positive beta shape.
/// @param b Second positive beta shape.
/// @param x Argument below (a+1)/(a+b+2).
/// @param max_iterations Iteration limit, default 200.
/// @return Continued fraction before multiplying by the beta prefactor over a.
template <typename Real>
inline Real incomplete_beta_cf(Real a, Real b, Real x, int max_iterations = 200) {
  if constexpr (std::is_same_v<Real, long double>)
    return datamunge_random_incomplete_beta_cf_ld(a, b, x, max_iterations);
  else
    return static_cast<Real>(datamunge_random_incomplete_beta_cf_f64(a, b, x, max_iterations));
}

// Regularized incomplete beta function I_x(a, b), used to derive the
// Student-t and F cumulative distribution functions from the incomplete
// beta relation (Abramowitz & Stegun 26.5.28 / 26.6.2).
inline double regularized_incomplete_beta(double a, double b, double x) {
  return detail::checked<double>([&](double* out) { return datamunge_random_regularized_incomplete_beta(a, b, x, out); });
}

// Bisection on a monotonically increasing CDF, expanding the bracket until
// it contains p. Used for quantile functions without a closed form.
template <typename CdfFn>
inline double invert_monotonic_cdf(double p, CdfFn cdf, double lo, double hi) {
  const auto trampoline = [](void* context, double at, double* out) -> datamunge_status {
    return base::guard([&] { *out = (*static_cast<CdfFn*>(context))(at); });
  };
  return checked<double>([&](double* out) { return datamunge_random_invert_cdf(p, trampoline, &cdf, lo, hi, out); });
}

/// @brief Series expansion for the regularized lower incomplete gamma function.
/// @param a Positive shape.
/// @param x Nonnegative argument below a + 1.
/// @return Lower probability P(a,x).
inline double incomplete_gamma_series(double a, double x) {
  return datamunge_random_incomplete_gamma_series(a, x);
}

/// @brief Continued-fraction expansion for the regularized upper incomplete gamma function.
/// @param a Positive shape.
/// @param x Positive argument, normally at least a + 1.
/// @return Upper probability Q(a,x).
inline double incomplete_gamma_cf(double a, double x) {
  return datamunge_random_incomplete_gamma_cf(a, x);
}

// Regularized lower incomplete gamma function P(a, x) = gamma(a, x) / Gamma(a), used to
// derive the chi-squared cumulative distribution function.
inline double regularized_lower_incomplete_gamma(double a, double x) {
  return detail::checked<double>([&](double* out) { return datamunge_random_regularized_lower_incomplete_gamma(a, x, out); });
}

inline double log_choose(double n, double k) {
  return datamunge_random_log_choose(n, k);
}

} // namespace detail

/// @brief Digamma function \f$\psi(x)=\frac{d}{dx}\log\Gamma(x)\f$.
///
/// Uses the recurrence \f$\psi(x)=\psi(x+1)-1/x\f$ up to x >= 16, then the asymptotic series, and the
/// reflection formula for negative noninteger x. Accurate to a few ulps for x > 0.
/// @param x Argument (not a nonpositive integer).
/// @return \f$\psi(x)\f$; NaN at nonpositive integers and for NaN input.
/// @par Example
/// @code
/// std::println("{:.6f}", dm::random::digamma(1.0)); // -0.577216
/// @endcode
inline double digamma(double x) {
  return datamunge_random_digamma(x);
}

/// @brief Trigamma function \f$\psi'(x)\f$.
///
/// Recurrence \f$\psi'(x)=\psi'(x+1)+1/x^2\f$ up to x >= 16, then the asymptotic series; reflection for negative
/// noninteger x.
/// @param x Argument (not a nonpositive integer).
/// @return \f$\psi'(x)\f$; +infinity at nonpositive integers, NaN for NaN input.
/// @par Example
/// @code
/// std::println("{:.6f}", dm::random::trigamma(1.0)); // 1.644934
/// @endcode
inline double trigamma(double x) {
  return datamunge_random_trigamma(x);
}

inline double uniform_pdf(double x, double a = 0.0, double b = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_uniform_pdf(x, a, b, out); });
}

inline double uniform_cdf(double x, double a = 0.0, double b = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_uniform_cdf(x, a, b, out); });
}

inline double uniform_quantile(double p, double a = 0.0, double b = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_uniform_quantile(p, a, b, out); });
}

inline double normal_pdf(double x, double mean = 0.0, double sd = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_normal_pdf(x, mean, sd, out); });
}

inline double normal_cdf(double x, double mean = 0.0, double sd = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_normal_cdf(x, mean, sd, out); });
}

inline double normal_quantile(double p, double mean = 0.0, double sd = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_normal_quantile(p, mean, sd, out); });
}

inline double lognormal_pdf(double x, double log_mean = 0.0, double log_sd = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_lognormal_pdf(x, log_mean, log_sd, out); });
}

inline double lognormal_cdf(double x, double log_mean = 0.0, double log_sd = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_lognormal_cdf(x, log_mean, log_sd, out); });
}

inline double lognormal_quantile(double p, double log_mean = 0.0, double log_sd = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_lognormal_quantile(p, log_mean, log_sd, out); });
}

inline double exponential_pdf(double x, double rate = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_exponential_pdf(x, rate, out); });
}

inline double exponential_cdf(double x, double rate = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_exponential_cdf(x, rate, out); });
}

inline double exponential_quantile(double p, double rate = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_exponential_quantile(p, rate, out); });
}

inline double laplace_pdf(double x, double location = 0.0, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_laplace_pdf(x, location, scale, out); });
}

inline double laplace_cdf(double x, double location = 0.0, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_laplace_cdf(x, location, scale, out); });
}

inline double laplace_quantile(double p, double location = 0.0, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_laplace_quantile(p, location, scale, out); });
}

inline double logistic_pdf(double x, double location = 0.0, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_logistic_pdf(x, location, scale, out); });
}

inline double logistic_cdf(double x, double location = 0.0, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_logistic_cdf(x, location, scale, out); });
}

inline double logistic_quantile(double p, double location = 0.0, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_logistic_quantile(p, location, scale, out); });
}

inline double cauchy_pdf(double x, double location = 0.0, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_cauchy_pdf(x, location, scale, out); });
}

inline double cauchy_cdf(double x, double location = 0.0, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_cauchy_cdf(x, location, scale, out); });
}

inline double cauchy_quantile(double p, double location = 0.0, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_cauchy_quantile(p, location, scale, out); });
}

inline double weibull_pdf(double x, double shape, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_weibull_pdf(x, shape, scale, out); });
}

inline double weibull_cdf(double x, double shape, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_weibull_cdf(x, shape, scale, out); });
}

inline double weibull_quantile(double p, double shape, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_weibull_quantile(p, shape, scale, out); });
}

inline double rayleigh_pdf(double x, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_rayleigh_pdf(x, scale, out); });
}

inline double rayleigh_cdf(double x, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_rayleigh_cdf(x, scale, out); });
}

inline double rayleigh_quantile(double p, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_rayleigh_quantile(p, scale, out); });
}

inline double pareto_pdf(double x, double shape, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_pareto_pdf(x, shape, scale, out); });
}

inline double pareto_cdf(double x, double shape, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_pareto_cdf(x, shape, scale, out); });
}

inline double pareto_quantile(double p, double shape, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_pareto_quantile(p, shape, scale, out); });
}

inline double gumbel_pdf(double x, double location = 0.0, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_gumbel_pdf(x, location, scale, out); });
}

inline double gumbel_cdf(double x, double location = 0.0, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_gumbel_cdf(x, location, scale, out); });
}

inline double gumbel_quantile(double p, double location = 0.0, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_gumbel_quantile(p, location, scale, out); });
}

inline double bernoulli_pdf(int k, double p) {
  return detail::checked<double>([&](double* out) { return datamunge_random_bernoulli_pdf(k, p, out); });
}

inline double bernoulli_cdf(int k, double p) {
  return detail::checked<double>([&](double* out) { return datamunge_random_bernoulli_cdf(k, p, out); });
}

inline int bernoulli_quantile(double q, double p) {
  return detail::checked<int>([&](int* out) { return datamunge_random_bernoulli_quantile(q, p, out); });
}

inline double geometric_pdf(std::size_t k, double p) {
  return detail::checked<double>([&](double* out) { return datamunge_random_geometric_pdf(k, p, out); });
}

inline double geometric_cdf(std::size_t k, double p) {
  return detail::checked<double>([&](double* out) { return datamunge_random_geometric_cdf(k, p, out); });
}

inline std::size_t geometric_quantile(double q, double p) {
  return detail::checked<std::size_t>([&](std::size_t* out) { return datamunge_random_geometric_quantile(q, p, out); });
}

inline double poisson_pdf(std::size_t k, double lambda) {
  return detail::checked<double>([&](double* out) { return datamunge_random_poisson_pdf(k, lambda, out); });
}

inline double poisson_cdf(std::size_t k, double lambda) {
  return detail::checked<double>([&](double* out) { return datamunge_random_poisson_cdf(k, lambda, out); });
}

inline std::size_t poisson_quantile(double q, double lambda) {
  return detail::checked<std::size_t>([&](std::size_t* out) { return datamunge_random_poisson_quantile(q, lambda, out); });
}

inline double student_t_pdf(double x, double df) {
  return detail::checked<double>([&](double* out) { return datamunge_random_student_t_pdf(x, df, out); });
}

inline double student_t_cdf(double x, double df) {
  return detail::checked<double>([&](double* out) { return datamunge_random_student_t_cdf(x, df, out); });
}

inline double student_t_quantile(double p, double df) {
  return detail::checked<double>([&](double* out) { return datamunge_random_student_t_quantile(p, df, out); });
}

inline double f_pdf(double x, double df1, double df2) {
  return detail::checked<double>([&](double* out) { return datamunge_random_f_pdf(x, df1, df2, out); });
}

inline double f_cdf(double x, double df1, double df2) {
  return detail::checked<double>([&](double* out) { return datamunge_random_f_cdf(x, df1, df2, out); });
}

inline double f_quantile(double p, double df1, double df2) {
  return detail::checked<double>([&](double* out) { return datamunge_random_f_quantile(p, df1, df2, out); });
}

/// @brief Density of the Beta(\f$a,b\f$) distribution on \f$[0,1]\f$.
/// @param x  Point.
/// @param a  First shape (\f$>0\f$).
/// @param b  Second shape (\f$>0\f$).
/// @return \f$x^{a-1}(1-x)^{b-1}/B(a,b)\f$, 0 outside \f$[0,1]\f$.
/// @throws std::invalid_argument  If a shape is not positive.
///
/// @par Example
/// @code
/// std::print("{:.4f}\n", dm::random::beta_pdf(0.5, 2.0, 2.0));  // 1.5000
/// @endcode
inline double beta_pdf(double x, double a, double b) {
  return detail::checked<double>([&](double* out) { return datamunge_random_beta_pdf(x, a, b, out); });
}

/// @brief Distribution function of the Beta(\f$a,b\f$) distribution.
/// @param x  Point.
/// @param a  First shape (\f$>0\f$).
/// @param b  Second shape (\f$>0\f$).
/// @return The regularized incomplete beta function \f$I_x(a,b)\f$ (0 below 0, 1 above 1).
/// @throws std::invalid_argument  If a shape is not positive.
///
/// @par Example
/// @code
/// std::print("{:.4f}\n", dm::random::beta_cdf(0.9, 18.0, 2.0));  // 0.4203
/// @endcode
inline double beta_cdf(double x, double a, double b) {
  return detail::checked<double>([&](double* out) { return datamunge_random_beta_cdf(x, a, b, out); });
}

/// @brief Quantile function of the Beta(\f$a,b\f$) distribution, by bisection.
/// @param p  Probability in \f$[0,1]\f$.
/// @param a  First shape (\f$>0\f$).
/// @param b  Second shape (\f$>0\f$).
/// @return The \f$x\f$ with \f$I_x(a,b)=p\f$.
/// @throws std::invalid_argument  If @p p is not a probability or a shape is not positive.
///
/// @par Example
/// @code
/// std::print("{:.4f}\n", dm::random::beta_quantile(0.5, 1.0, 1.0));  // 0.5000
/// @endcode
inline double beta_quantile(double p, double a, double b) {
  return detail::checked<double>([&](double* out) { return datamunge_random_beta_quantile(p, a, b, out); });
}

inline double chi_squared_pdf(double x, double df) {
  return detail::checked<double>([&](double* out) { return datamunge_random_chi_squared_pdf(x, df, out); });
}

inline double chi_squared_cdf(double x, double df) {
  return detail::checked<double>([&](double* out) { return datamunge_random_chi_squared_cdf(x, df, out); });
}

/// @brief Upper tail \f$P(X>x)\f$ of the chi-squared distribution, accurate far into the tail.
///
/// Unlike `1 - chi_squared_cdf(x, df)`, which rounds to 0 below about 1e-16, this evaluates the
/// regularized upper incomplete gamma function directly (continued fraction for x/2 >= df/2 + 1).
/// @param x Quantile.
/// @param df Degrees of freedom (> 0).
/// @return The survival probability in [0, 1].
/// @throws std::invalid_argument If df is not positive.
/// @par Example
/// @code
/// std::println("{:.3e}", dm::random::chi_squared_survival(152.233, 12.0)); // 1.997e-26
/// @endcode
inline double chi_squared_survival(double x, double df) {
  return detail::checked<double>([&](double* out) { return datamunge_random_chi_squared_survival(x, df, out); });
}

inline double chi_squared_quantile(double p, double df) {
  return detail::checked<double>([&](double* out) { return datamunge_random_chi_squared_quantile(p, df, out); });
}

namespace detail {

/// @brief Validates the positive finite parameters of a gamma distribution.
/// @param shape Gamma shape.
/// @param scale Gamma scale.
/// @throws std::invalid_argument Nonpositive or nonfinite shape or scale.
inline void check_gamma_parameters(double shape, double scale) {
  base::check(datamunge_random_check_gamma_parameters(shape, scale));
}

/// @brief Evaluates the gamma saddle-point divergence d - log(1 + d).
/// @param d Scaled displacement from the gamma mean.
/// @return Nonnegative divergence, or infinity at the lower boundary.
inline long double gamma_divergence(long double d) {
  return datamunge_random_gamma_divergence(d);
}

/// @brief Evaluates both gamma tails using series, continued fractions, or the leading uniform expansion.
/// @param scaled Positive scale-one variate, possibly infinite.
/// @param shape Positive finite gamma shape.
/// @param lower_tail Selects lower (true) or upper (false) probability.
/// @return Requested probability.
inline double gamma_probability(long double scaled, double shape, bool lower_tail) {
  return datamunge_random_gamma_probability(scaled, shape, lower_tail);
}

} // namespace detail

/// @brief Evaluates the shape/scale gamma density, like R's dgamma().
/// @param x Point at which to evaluate the density.
/// @param shape Positive finite shape.
/// @param scale Positive finite scale, default 1.
/// @return Density, including the limiting value at zero.
/// @throws std::invalid_argument Invalid parameters or NaN observation.
/// @par Example
/// @code
/// std::print("{:.4f}\n", dm::random::gamma_pdf(2, 1, 2)); // 0.1839
/// @endcode
/// @par References
/// - https://stat.ethz.ch/R-manual/R-devel/library/stats/html/GammaDist.html
/// @see gamma_cdf()
inline double gamma_pdf(double x, double shape, double scale = 1.0) {
  return detail::checked<double>([&](double* out) { return datamunge_random_gamma_pdf(x, shape, scale, out); });
}

/// @brief Evaluates the lower or upper gamma tail, like R's pgamma().
///
/// Uses the incomplete gamma series and continued fraction, with a uniform
/// asymptotic expansion for large shape. Computes a small upper tail directly.
/// @param x Query value, including signed infinities.
/// @param shape Positive finite shape.
/// @param scale Positive finite scale, default 1.
/// @param lower_tail True for P(X <= x), false for P(X > x), default true.
/// @return Probability in [0, 1].
/// @throws std::invalid_argument Invalid parameters or NaN query.
/// @par Example
/// @code
/// std::print("{:.4f}\n", dm::random::gamma_cdf(2, 1, 2, false)); // 0.3679
/// @endcode
/// @par References
/// - https://dlmf.nist.gov/8.7
/// - https://dlmf.nist.gov/8.12
/// @see gamma_quantile()
inline double gamma_cdf(double x, double shape, double scale = 1.0, bool lower_tail = true) {
  return detail::checked<double>([&](double* out) { return datamunge_random_gamma_cdf(x, shape, scale, lower_tail, out); });
}

/// @brief Inverts the shape/scale gamma CDF, like R's qgamma().
///
/// Bisects on the log scale using the supplied tail, so upper-tail probabilities
/// need not be subtracted from one. Returns infinity above double range and zero
/// for a quantile strictly below the smallest positive double.
/// @param probability Tail probability in [0, 1].
/// @param shape Positive finite shape.
/// @param scale Positive finite scale, default 1.
/// @param lower_tail True for lower-tail probability, false for upper, default true.
/// @return Nonnegative quantile, with the natural zero and infinity endpoints.
/// @throws std::invalid_argument Invalid probability or parameters.
/// @par Example
/// @code
/// std::print("{:.4f}\n", dm::random::gamma_quantile(.5, 1, 2)); // 1.3863
/// @endcode
/// @par References
/// - https://stat.ethz.ch/R-manual/R-devel/library/stats/html/GammaDist.html
/// @see gamma_cdf()
inline double gamma_quantile(double probability, double shape, double scale = 1.0,
                             bool lower_tail = true) {
  return detail::checked<double>([&](double* out) { return datamunge_random_gamma_quantile(probability, shape, scale, lower_tail, out); });
}

inline double binomial_pdf(std::size_t k, std::size_t n, double p) {
  return detail::checked<double>([&](double* out) { return datamunge_random_binomial_pdf(k, n, p, out); });
}

inline double binomial_cdf(std::size_t k, std::size_t n, double p) {
  return detail::checked<double>([&](double* out) { return datamunge_random_binomial_cdf(k, n, p, out); });
}

/// @brief Inverts the binomial CDF, like R's qbinom().
///
/// Returns the smallest count whose CDF reaches the requested probability. Uses binary
/// search with a beta tail, or a probability recurrence when the success probability
/// is too small for its complement to be represented accurately.
/// @param probability Cumulative probability in [0, 1].
/// @param n Number of Bernoulli trials, including zero.
/// @param p Probability of success per trial in [0, 1].
/// @return Count in the support. At probabilities zero and one, returns the support extremes.
/// @throws std::invalid_argument Invalid probability or success probability.
/// @par Example
/// @code
/// std::print("{}\n", dm::random::binomial_quantile(.5, 10, .3)); // 3
/// @endcode
/// @par References
/// - https://stat.ethz.ch/R-manual/R-devel/library/stats/html/Binomial.html
/// @see binomial_cdf()
inline std::size_t binomial_quantile(double probability, std::size_t n, double p) {
  return detail::checked<std::size_t>([&](std::size_t* out) { return datamunge_random_binomial_quantile(probability, n, p, out); });
}

// Hypergeometric distribution: drawing n items without replacement from a population of
// size population containing successes_in_population successes; pmf/cdf of the number of
// successes k in the sample. Used by Fisher's exact test.
inline double hypergeometric_pdf(std::size_t k, std::size_t population, std::size_t successes_in_population,
                                  std::size_t n) {
  return datamunge_random_hypergeometric_pdf(k, population, successes_in_population, n);
}

inline double hypergeometric_cdf(std::size_t k, std::size_t population, std::size_t successes_in_population,
                                  std::size_t n) {
  return datamunge_random_hypergeometric_cdf(k, population, successes_in_population, n);
}

/// @brief Inverts the hypergeometric CDF, like R's qhyper().
///
/// Enumerates representable relative masses outward from the mode before accumulating
/// the selected tail. This avoids seeding the recurrence with an underflowed tail mass.
/// @param probability Cumulative probability in [0, 1].
/// @param population Population size.
/// @param successes_in_population Number of successes, at most population.
/// @param n Number drawn without replacement, at most population.
/// @return The smallest count reaching the requested CDF, with endpoints on the finite support.
/// @throws std::invalid_argument Invalid probability or population counts.
/// @par Example
/// @code
/// std::print("{}\n", dm::random::hypergeometric_quantile(.5, 20, 7, 5)); // 2
/// @endcode
/// @par References
/// - https://stat.ethz.ch/R-manual/R-devel/library/stats/html/Hypergeometric.html
/// @see hypergeometric_cdf()
inline std::size_t hypergeometric_quantile(double probability, std::size_t population,
                                           std::size_t successes_in_population, std::size_t n) {
  return detail::checked<std::size_t>([&](std::size_t* out) { return datamunge_random_hypergeometric_quantile(probability, population, successes_in_population, n, out); });
}

} // namespace datamunge::random
