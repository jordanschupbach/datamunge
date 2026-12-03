/** @file power_transform.h
 *  @brief Box-Cox and Yeo-Johnson power transforms with profile-likelihood fitting.
 *
 *  C++: datamunge/stats/power_transform.hpp (PowerTransformFamily, FittedPowerTransform) wraps this API.
 */
#ifndef DATAMUNGE_STATS_POWER_TRANSFORM_H
#define DATAMUNGE_STATS_POWER_TRANSFORM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Transformation formula (C++ PowerTransformFamily). */
typedef enum datamunge_stats_PowerTransformFamily {
  DATAMUNGE_STATS_POWER_TRANSFORM_FAMILY_BOX_COX = 0,    /**< Unshifted Box-Cox for positive inputs. */
  DATAMUNGE_STATS_POWER_TRANSFORM_FAMILY_YEO_JOHNSON = 1 /**< Yeo-Johnson for all finite inputs. */
} datamunge_stats_PowerTransformFamily;

/** @brief A fitted transform (C++ FittedPowerTransform). */
typedef struct datamunge_stats_FittedPowerTransform {
  datamunge_stats_PowerTransformFamily family; /**< Formula. */
  double lambda;                               /**< Power. */
  double profile_log_likelihood;               /**< Maximized Gaussian profile log likelihood (no constant). */
  int at_search_limit;                         /**< Whether lambda is a search endpoint. */
} datamunge_stats_FittedPowerTransform;

/** @brief Transforms one observation.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("power transform: invalid family or power",
 *          "power transform: invalid observation") or DATAMUNGE_OVERFLOW ("power transform: result exceeds the
 *          finite double range", "power transform: result rounds to zero", "power transform: result rounds
 *          outside the invertible range"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_FittedPowerTransform_apply(
    const datamunge_stats_FittedPowerTransform* transform, double value, double* out);

/** @brief Inverts one transformed observation.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("power transform: invalid family or power",
 *          "power transform: transformed observation must be finite", "power transform: value is outside the
 *          inverse domain") or DATAMUNGE_OVERFLOW (range errors as for apply, "power transform: inverse
 *          underflows the positive domain"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_FittedPowerTransform_inverse(
    const datamunge_stats_FittedPowerTransform* transform, double value, double* out);

/** @brief Fits Box-Cox lambda in [lower, upper] by golden-section search on asinh scales plus the endpoints.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("power transform: search bounds must be finite and
 *          increasing", "power transform: need distinct observations, all positive for Box–Cox", the shared
 *          sample check), a golden-section error, DATAMUNGE_OVERFLOW or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_box_cox(const double* x, size_t n, double lower, double upper,
                                                             datamunge_stats_FittedPowerTransform* out);

/** @brief Fits Yeo-Johnson lambda (as datamunge_stats_fit_box_cox()). */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_yeo_johnson(const double* x, size_t n, double lower,
                                                                 double upper,
                                                                 datamunge_stats_FittedPowerTransform* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_POWER_TRANSFORM_H */
