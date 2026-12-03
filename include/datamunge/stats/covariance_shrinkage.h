/** @file covariance_shrinkage.h
 *  @brief Spherical-target covariance shrinkage: Ledoit-Wolf and Gaussian oracle-approximating
 *         (OAS) estimators, computed in long double on a common working scale.
 *
 *  C++: datamunge/stats/covariance_shrinkage.hpp (ledoit_wolf_covariance,
 *  oracle_approximating_covariance) wraps this API.
 */
#ifndef DATAMUNGE_STATS_COVARIANCE_SHRINKAGE_H
#define DATAMUNGE_STATS_COVARIANCE_SHRINKAGE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A shrunk covariance (C++ CovarianceShrinkageResult). Arrays are library-allocated;
 *         release them with datamunge_stats_CovarianceShrinkageResult_clear(). */
typedef struct datamunge_stats_CovarianceShrinkageResult {
  double* covariance;     /**< p x p shrunk covariance (row-major, input column order). */
  size_t  p;              /**< Number of variables. */
  double* location;       /**< p column means subtracted before fitting (0 when assumed centered). */
  double  shrinkage;      /**< Weight on the spherical target, in [0, 1]. */
  double  target_variance; /**< Common diagonal of the spherical target. */
} datamunge_stats_CovarianceShrinkageResult;

/** @brief Ledoit-Wolf shrinkage of the empirical covariance of the rows of @p observations.
 *  @param observations n x p data.  @param assume_centered Nonzero to skip centering.
 *  @param out Receives the result (overwritten; clear it afterwards).
 *  @return DATAMUNGE_OK; the empirical-covariance errors (DATAMUNGE_INVALID_ARGUMENT "empirical
 *          covariance: invalid or insufficient data", DATAMUNGE_LENGTH_ERROR); DATAMUNGE_OVERFLOW
 *          ("covariance shrinkage: fitted covariance exceeds double precision range", "covariance
 *          shrinkage: a positive variance underflows double precision"); or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ledoit_wolf_covariance(
    datamunge_cmat_f64 observations, int assume_centered, datamunge_stats_CovarianceShrinkageResult* out);

/** @brief Oracle-approximating shrinkage (Chen et al. 2010) of the rows of @p observations.
 *  @return As datamunge_stats_ledoit_wolf_covariance(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_oracle_approximating_covariance(
    datamunge_cmat_f64 observations, int assume_centered, datamunge_stats_CovarianceShrinkageResult* out);

/** @brief Releases the arrays of @p result and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_CovarianceShrinkageResult_clear(datamunge_stats_CovarianceShrinkageResult* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_COVARIANCE_SHRINKAGE_H */
