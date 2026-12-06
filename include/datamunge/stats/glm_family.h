/** @file glm_family.h
 *  @brief Response families, link functions, variances and deviance for generalized linear models.
 *  C++: datamunge/stats/glm.hpp.
 */
#ifndef DATAMUNGE_STATS_GLM_FAMILY_H
#define DATAMUNGE_STATS_GLM_FAMILY_H

#include <datamunge/base/status.h>

DATAMUNGE_C_BEGIN

/** @brief Response distribution of a generalized linear model.
 *  @par Example
 *  @code
 *  datamunge_stats_GLMFamily family = DATAMUNGE_STATS_GLM_POISSON;
 *  @endcode
 *  @see datamunge_stats_glm_variance */
typedef enum datamunge_stats_GLMFamily {
  DATAMUNGE_STATS_GLM_GAUSSIAN, /**< Constant variance and identity link. */
  DATAMUNGE_STATS_GLM_BINOMIAL, /**< Bernoulli or grouped counts, logit link by default. */
  DATAMUNGE_STATS_GLM_POISSON,  /**< Variance equal to the mean and log link. */
  DATAMUNGE_STATS_GLM_GAMMA     /**< Variance equal to the squared mean and inverse link. */
} datamunge_stats_GLMFamily;

/** @brief Link scale for binomial means.
 *  @par Example
 *  @code
 *  datamunge_stats_GLMBinomialLink link = DATAMUNGE_STATS_GLM_PROBIT;
 *  @endcode
 *  @see datamunge_stats_glm_link */
typedef enum datamunge_stats_GLMBinomialLink {
  DATAMUNGE_STATS_GLM_LOGIT,   /**< Log odds. */
  DATAMUNGE_STATS_GLM_PROBIT,  /**< Standard normal quantile. */
  DATAMUNGE_STATS_GLM_CLOGLOG /**< Complementary log-log. */
} datamunge_stats_GLMBinomialLink;

/** @brief Maps a family mean to its link scale.
 *  @param f Response family.
 *  @param mu In-domain mean.
 *  @param binomial Link for binomial means, ignored for other families.
 *  @param out Receives the linear predictor.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a missing output, or a normal-quantile error.
 *  @par Example
 *  @code
 *  double eta;
 *  datamunge_stats_glm_link(DATAMUNGE_STATS_GLM_BINOMIAL, .5, DATAMUNGE_STATS_GLM_LOGIT, &eta);
 *  @endcode
 *  @see datamunge_stats_glm_inverse_link */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_link(datamunge_stats_GLMFamily f, double mu,
    datamunge_stats_GLMBinomialLink binomial, double* out);

/** @brief Maps a linear predictor to a family mean.
 *  @param f Response family.
 *  @param eta Linear predictor.
 *  @param binomial Link for binomial means, ignored for other families.
 *  @return Mean, clipped to [machine epsilon, 1-machine epsilon] for binomial models.
 *  @par Example
 *  @code
 *  double probability = datamunge_stats_glm_inverse_link(DATAMUNGE_STATS_GLM_BINOMIAL, 0, DATAMUNGE_STATS_GLM_LOGIT);
 *  @endcode
 *  @see datamunge_stats_glm_link */
DATAMUNGE_C_API double datamunge_stats_glm_inverse_link(datamunge_stats_GLMFamily f, double eta,
    datamunge_stats_GLMBinomialLink binomial);

/** @brief Computes the inverse-link derivative.
 *  @param f Response family.
 *  @param eta Linear predictor.
 *  @param mu Corresponding mean.
 *  @param binomial Link for binomial means, ignored for other families.
 *  @return d mu/d eta; probit and complementary log-log derivatives have a machine epsilon floor.
 *  @par Example
 *  @code
 *  double slope = datamunge_stats_glm_mean_derivative(DATAMUNGE_STATS_GLM_BINOMIAL, 0, .5, DATAMUNGE_STATS_GLM_LOGIT);
 *  @endcode
 *  @see datamunge_stats_glm_link_derivative */
DATAMUNGE_C_API double datamunge_stats_glm_mean_derivative(datamunge_stats_GLMFamily f, double eta, double mu,
    datamunge_stats_GLMBinomialLink binomial);

/** @brief Computes the derivative of a family's default link.
 *  @param f Response family.
 *  @param mu In-domain mean.
 *  @return d eta/d mu on the default link scale.
 *  @par Example
 *  @code
 *  double slope = datamunge_stats_glm_link_derivative(DATAMUNGE_STATS_GLM_BINOMIAL, .5);
 *  @endcode
 *  @see datamunge_stats_glm_mean_derivative */
DATAMUNGE_C_API double datamunge_stats_glm_link_derivative(datamunge_stats_GLMFamily f, double mu);

/** @brief Computes the unscaled response variance at a family mean.
 *  @param f Response family.
 *  @param mu In-domain mean.
 *  @return V(mu), before multiplying by dispersion.
 *  @par Example
 *  @code
 *  double variance = datamunge_stats_glm_variance(DATAMUNGE_STATS_GLM_BINOMIAL, .5);
 *  @endcode
 *  @see datamunge_stats_glm_unit_deviance */
DATAMUNGE_C_API double datamunge_stats_glm_variance(datamunge_stats_GLMFamily f, double mu);

/** @brief Evaluates a Poisson-form deviance component, preserving small differences.
 *  @param x Nonnegative observed count.
 *  @param mean Nonnegative expected count.
 *  @return x log(x/mean) + mean - x, with the usual zero-count limits.
 *  @par Example
 *  @code
 *  long double part = datamunge_stats_binomial_deviance_part(0, 3);
 *  @endcode
 *  @see datamunge_stats_glm_unit_deviance */
DATAMUNGE_C_API long double datamunge_stats_binomial_deviance_part(long double x, long double mean);

/** @brief Evaluates the deviance of an observation relative to a fitted mean.
 *  @param f Response family.
 *  @param y Observed response, or a success proportion for grouped binomial data.
 *  @param mu Fitted mean.
 *  @return Unweighted deviance contribution, possibly infinite at the boundary.
 *  @par Example
 *  @code
 *  double deviance = datamunge_stats_glm_unit_deviance(DATAMUNGE_STATS_GLM_GAUSSIAN, 2, 1);
 *  @endcode
 *  @see datamunge_stats_glm_variance */
DATAMUNGE_C_API double datamunge_stats_glm_unit_deviance(datamunge_stats_GLMFamily f, double y, double mu);

/** @brief Validates an ungrouped response according to the family domain.
 *  @param f Response family.
 *  @param y Response value.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for nonfinite or out-of-domain values.
 *  @par Example
 *  @code
 *  datamunge_status valid = datamunge_stats_glm_validate_response(DATAMUNGE_STATS_GLM_BINOMIAL, 1);
 *  @endcode
 *  @see datamunge_stats_glm_unit_deviance */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_validate_response(datamunge_stats_GLMFamily f, double y);

/** @brief Computes the link derivative used in an IRLS working response.
 *  @param family Response family.
 *  @param eta Linear predictor.
 *  @param mu Corresponding mean.
 *  @param link Link for binomial means, ignored for other families.
 *  @return d eta/d mu using the alternate binomial links' derivative floor when applicable.
 *  @par Example
 *  @code
 *  double slope = datamunge_stats_glm_working_derivative(DATAMUNGE_STATS_GLM_BINOMIAL, 0, .5, DATAMUNGE_STATS_GLM_LOGIT);
 *  @endcode
 *  @see datamunge_stats_glm_mean_derivative */
DATAMUNGE_C_API double datamunge_stats_glm_working_derivative(datamunge_stats_GLMFamily family, double eta, double mu,
    datamunge_stats_GLMBinomialLink link);

/** @brief Initializes a family mean before the first IRLS update.
 *  @param family Response family.
 *  @param y In-domain response or success proportion.
 *  @param prior Positive effective prior weight.
 *  @return Initial family mean.
 *  @par Example
 *  @code
 *  double mu = datamunge_stats_glm_initial_mean(DATAMUNGE_STATS_GLM_BINOMIAL, 1, 1);
 *  @endcode
 *  @see datamunge_stats_glm_link */
DATAMUNGE_C_API double datamunge_stats_glm_initial_mean(datamunge_stats_GLMFamily family, double y, double prior);

DATAMUNGE_C_END

#endif
