/** @file distributions.h
 *  @brief Log densities and log mass functions (plain double evaluation) for Bayesian models.
 *
 *  These are the `double` overloads of datamunge/bayes/distributions.hpp, which wraps this API.
 *  The `autodiff::Var` overloads stay C++ (reverse-mode automatic differentiation has no C
 *  scalar type). The functions cannot fail: invalid parameters give NaN or infinities exactly
 *  as the formulas do.
 */
#ifndef DATAMUNGE_BAYES_DISTRIBUTIONS_H
#define DATAMUNGE_BAYES_DISTRIBUTIONS_H

#include <datamunge/base/export.h>

DATAMUNGE_C_BEGIN

/** @brief Normal log density -log(sigma) - log(2 pi)/2 - ((x - mu)/sigma)^2 / 2. */
DATAMUNGE_C_API double datamunge_bayes_normal_lpdf(double x, double mu, double sigma);
/** @brief Cauchy log density -log(pi gamma) - log(1 + ((x - x0)/gamma)^2). */
DATAMUNGE_C_API double datamunge_bayes_cauchy_lpdf(double x, double x0, double gamma);
/** @brief Laplace log density -log(2 b) - |x - mu| / b. */
DATAMUNGE_C_API double datamunge_bayes_laplace_lpdf(double x, double mu, double b);
/** @brief Exponential log density log(rate) - rate x. */
DATAMUNGE_C_API double datamunge_bayes_exponential_lpdf(double x, double rate);
/** @brief Gamma(shape, rate) log density. */
DATAMUNGE_C_API double datamunge_bayes_gamma_lpdf(double x, double shape, double rate);
/** @brief Beta(alpha, beta) log density. */
DATAMUNGE_C_API double datamunge_bayes_beta_lpdf(double x, double alpha, double beta);
/** @brief Student's t log density with nu degrees of freedom, location mu and scale sigma. */
DATAMUNGE_C_API double datamunge_bayes_student_t_lpdf(double x, double nu, double mu, double sigma);
/** @brief Stable softplus max(x, 0) + log1p(exp(-|x|)) = log(1 + exp(x)). */
DATAMUNGE_C_API double datamunge_bayes_softplus(double x);
/** @brief Stable log(exp(a) + exp(b)) = max(a, b) + softplus(-|a - b|). */
DATAMUNGE_C_API double datamunge_bayes_log_add_exp(double a, double b);
/** @brief Bernoulli log mass of y in {0, 1} with logit probability logit_p. */
DATAMUNGE_C_API double datamunge_bayes_bernoulli_logit_lpmf(double y, double logit_p);
/** @brief Poisson log mass of count y with log rate log_rate. */
DATAMUNGE_C_API double datamunge_bayes_poisson_log_lpmf(double y, double log_rate);
/** @brief Binomial log mass of successes out of trials with logit probability logit_p. */
DATAMUNGE_C_API double datamunge_bayes_binomial_logit_lpmf(double successes, double trials, double logit_p);
/** @brief Negative binomial (mean, precision) log mass of y with log mean log_mean. */
DATAMUNGE_C_API double datamunge_bayes_neg_binomial_2_log_lpmf(double y, double log_mean, double precision);
/** @brief Gamma log density of y with log mean log_mean and shape shape. */
DATAMUNGE_C_API double datamunge_bayes_gamma_log_mean_lpdf(double y, double log_mean, double shape);
/** @brief Zero-inflated Poisson log mass of y with log rate log_rate and structural-zero logit zero_logit.
 *
 *  When log_rate exceeds log(DBL_MAX) the Poisson zero mass is dropped (it rounds to -inf). */
DATAMUNGE_C_API double datamunge_bayes_zero_inflated_poisson_log_lpmf(double y, double log_rate, double zero_logit);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_DISTRIBUTIONS_H */
