/** @file information_filter.h
 *  @brief Information filter: the Kalman filter in (Y = P^-1, y = Y x) form, with an additive
 *         measurement update and a covariance-form predict.
 *
 *  C++: datamunge/filter/information_filter.hpp (class InformationFilter) wraps this API.
 *
 *  Matrices are row-major. Reference: Y. Bar-Shalom, X. R. Li and T. Kirubarajan (2001),
 *  Estimation with Applications to Tracking and Navigation, Wiley, section 7.2.
 */
#ifndef DATAMUNGE_FILTER_INFORMATION_FILTER_H
#define DATAMUNGE_FILTER_INFORMATION_FILTER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Filter state (library-allocated copies; release with
 *         datamunge_filter_InformationFilter_free()). */
typedef struct datamunge_filter_InformationFilter {
  double* F;     /**< n x n transition. */
  double* H;     /**< h_rows x n observation. */
  double* Q;     /**< n x n process covariance. */
  double* R;     /**< r_rows x r_cols measurement covariance (checked at update). */
  double* Y;     /**< n x n information matrix. */
  double* y;     /**< n information vector. */
  size_t n;      /**< State dimension. */
  size_t h_rows; /**< Measurement dimension. */
  size_t r_rows; /**< Rows of R. */
  size_t r_cols; /**< Columns of R. */
} datamunge_filter_InformationFilter;

/** @brief Initializes @p out from x0 (@p n values) and P0, copying the model.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("InformationFilter: F must be n x n where n =
 *          x0.size()", "InformationFilter: Q must be n x n", "InformationFilter: P0 must be n x n",
 *          "InformationFilter: H must have n columns"); DATAMUNGE_RUNTIME_ERROR for a singular P0;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_InformationFilter_init(
    const double* F, size_t f_rows, size_t f_cols, const double* H, size_t h_rows, size_t h_cols, const double* Q,
    size_t q_rows, size_t q_cols, const double* R, size_t r_rows, size_t r_cols, const double* x0, size_t n,
    const double* P0, size_t p_rows, size_t p_cols, datamunge_filter_InformationFilter* out);

/** @brief Releases the arrays of @p filter and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_filter_InformationFilter_free(datamunge_filter_InformationFilter* filter);

/** @brief Time update through covariance form (unchanged on error).
 *  @return DATAMUNGE_OK; DATAMUNGE_RUNTIME_ERROR for a singular matrix; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_InformationFilter_predict(datamunge_filter_InformationFilter* filter);

/** @brief Additive measurement update with @p z (@p z_size values; unchanged on error).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("InformationFilter::update: z size must match
 *          H.rows()", "lu: matrix must be square", "DenseMatrix::operator*: cols != rhs.rows");
 *          DATAMUNGE_RUNTIME_ERROR for a singular R; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_InformationFilter_update(datamunge_filter_InformationFilter* filter,
                                                                           const double* z, size_t z_size);

/** @brief State mean Y^-1 y into @p out (n values). */
DATAMUNGE_C_API datamunge_status datamunge_filter_InformationFilter_state(const datamunge_filter_InformationFilter* filter,
                                                                          double* out);

/** @brief Covariance Y^-1 into @p out (n x n). */
DATAMUNGE_C_API datamunge_status datamunge_filter_InformationFilter_covariance(
    const datamunge_filter_InformationFilter* filter, double* out);

/** @brief Predict then update for each of @p count measurements, writing the states to @p xs
 *         (count x n) and covariances to @p Ps (count x n x n). Stops at the first error, with the
 *         earlier outputs written. */
DATAMUNGE_C_API datamunge_status datamunge_filter_InformationFilter_filter(datamunge_filter_InformationFilter* filter,
                                                                           const double* const* z, const size_t* z_sizes,
                                                                           size_t count, double* xs, double* Ps);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FILTER_INFORMATION_FILTER_H */
