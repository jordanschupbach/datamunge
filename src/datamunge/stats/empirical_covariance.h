/** @file empirical_covariance.h
 *  @brief Private wide-precision empirical covariance with common data scaling, shared by the
 *         covariance estimators (shrinkage, graphical lasso).
 *  Library-internal (not installed). C++: empirical_covariance.hpp wraps it.
 */
#ifndef DATAMUNGE_STATS_EMPIRICAL_COVARIANCE_H
#define DATAMUNGE_STATS_EMPIRICAL_COVARIANCE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Centered observations and maximum-likelihood covariance on a common working scale.
 *  Arrays are library-allocated; release them with datamunge_stats_EmpiricalCovariance_clear(). */
typedef struct datamunge_stats_EmpiricalCovariance {
  long double* data;       /**< rows x cols working observations (row-major), centered and scaled. */
  size_t rows;             /**< Number of observations n. */
  size_t cols;             /**< Number of variables p. */
  long double* covariance; /**< p x p working covariance (row-major), divided by n. */
  double* location;        /**< p column means in original units, or zero when assumed centered. */
  long double scale;       /**< Common factor restoring original data units (1 for all-zero data). */
} datamunge_stats_EmpiricalCovariance;

/** @brief Computes the empirical covariance of the rows of @p observations in long double.
 *  @param assume_centered Nonzero to skip centering (location zero).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("empirical covariance: invalid or insufficient
 *          data") for no rows or columns, one row without assume_centered, or nonfinite values;
 *          DATAMUNGE_LENGTH_ERROR ("empirical covariance: dense workspace exceeds storage
 *          capacity"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_empirical_covariance(datamunge_cmat_f64 observations,
                                                                     int assume_centered,
                                                                     datamunge_stats_EmpiricalCovariance* out);

/** @brief Releases the arrays of @p result and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_EmpiricalCovariance_clear(datamunge_stats_EmpiricalCovariance* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_EMPIRICAL_COVARIANCE_H */
