#pragma once

/// @file glm_family.hpp
/// @brief Shared GLM family arithmetic for unpenalized and penalized fitting.

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/glm.hpp>
#include <datamunge/stats/glm_family.h>

/// @brief Internal statistics fitting helpers.
namespace datamunge::stats::detail {

/// @brief Maps the C++ family onto the matching native enumerator.
/// @param f C++ response family.
/// @return Native response family.
inline datamunge_stats_GLMFamily native_family(GLMFamily f) {
  return static_cast<datamunge_stats_GLMFamily>(f);
}

/// @brief Maps the C++ binomial link onto the matching native enumerator.
/// @param link C++ binomial link.
/// @return Native binomial link.
inline datamunge_stats_GLMBinomialLink native_link(GLMBinomialLink link) {
  return static_cast<datamunge_stats_GLMBinomialLink>(link);
}

/// @brief Maps a valid mean to its link scale.
/// @param f Response family.
/// @param mu Response-scale mean.
/// @param binomial Link for the binomial family.
/// @return Linear predictor.
inline double glm_link(GLMFamily f, double mu, GLMBinomialLink binomial = GLMBinomialLink::Logit) {
  double out = 0;
  base::check(datamunge_stats_glm_link(native_family(f), mu, native_link(binomial), &out));
  return out;
}

/// @brief Inverse link, with epsilon-bounded binomial probabilities.
/// @param f Response family.
/// @param eta Linear predictor.
/// @param binomial Link for the binomial family.
/// @return Response-scale mean.
inline double glm_inverse_link(GLMFamily f, double eta, GLMBinomialLink binomial = GLMBinomialLink::Logit) {
  return datamunge_stats_glm_inverse_link(native_family(f), eta, native_link(binomial));
}

/// @brief Evaluates d eta/d mu.
/// @param f Response family.
/// @param mu Valid mean.
/// @return Link derivative.
inline double glm_link_derivative(GLMFamily f, double mu) {
  return datamunge_stats_glm_link_derivative(native_family(f), mu);
}

/// @brief Unscaled exponential-family variance function V(mu).
/// @param f Response family.
/// @param mu Valid mean.
/// @return Unscaled variance.
inline double glm_variance(GLMFamily f, double mu) {
  return datamunge_stats_glm_variance(native_family(f), mu);
}

/// @brief Unweighted observation contribution to deviance.
/// @param f Response family.
/// @param y Observed response.
/// @param mu Mean in the family domain.
/// @return Unit deviance, possibly infinity at a null-model boundary.
inline double glm_unit_deviance(GLMFamily f, double y, double mu) {
  return datamunge_stats_glm_unit_deviance(native_family(f), y, mu);
}

/// @brief Rejects nonfinite or out-of-family responses.
/// @param f Response family.
/// @param y Response value.
inline void glm_validate_response(GLMFamily f, double y) {
  base::check(datamunge_stats_glm_validate_response(native_family(f), y));
}

} // namespace datamunge::stats::detail
