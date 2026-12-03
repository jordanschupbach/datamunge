/** @file kalman_filter.h
 *  @brief Linear covariance-form Kalman filtering and Rauch-Tung-Striebel smoothing.
 *
 *  Model x_k = F x_{k-1} + w (cov Q), z_k = H x_k + v (cov R). Matrices are contiguous row-major
 *  doubles; state x has n entries and covariance P is n x n. Every product, sum and LU inverse
 *  goes through the dense kernels of linalg/dense_matrix.h and linalg/decompositions.h, in the
 *  order of the C++ expressions they replace.
 *
 *  C++: datamunge/filter/kalman_filter.hpp wraps this API (datamunge::filter::KalmanFilter).
 *
 *  References: R. E. Kalman (1960), A new approach to linear filtering and prediction problems,
 *  J. Basic Eng. 82(1); H. E. Rauch, F. Tung and C. T. Striebel (1965), AIAA J. 3(8).
 */
#ifndef DATAMUNGE_FILTER_KALMAN_FILTER_H
#define DATAMUNGE_FILTER_KALMAN_FILTER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A borrowed linear-Gaussian model (row-major, contiguous). */
typedef struct datamunge_filter_KalmanModel {
  const double* F; /**< n x n transition. */
  const double* H; /**< m x n observation. */
  const double* Q; /**< n x n process covariance. */
  const double* R; /**< m x m measurement covariance. */
  size_t n;        /**< State dimension. */
  size_t m;        /**< Measurement dimension. */
} datamunge_filter_KalmanModel;

/** @brief Checks the shapes of a model for state dimension @p n (in the constructor's order).
 *  @return DATAMUNGE_INVALID_ARGUMENT naming the first inconsistent matrix. */
DATAMUNGE_C_API datamunge_status datamunge_filter_kalman_check_shapes(size_t n, size_t f_rows, size_t f_cols,
                                                                      size_t h_rows, size_t h_cols, size_t q_rows,
                                                                      size_t q_cols, size_t r_rows, size_t r_cols,
                                                                      size_t p_rows, size_t p_cols);

/** @brief Time update: x = F x, P = F P F^T + Q.
 *  @param model The model.
 *  @param x State (n), updated in place.
 *  @param P Covariance (n x n), updated in place.
 *  @return DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_kalman_predict(const datamunge_filter_KalmanModel* model, double* x,
                                                                 double* P);

/** @brief Measurement update with gain K = P H^T S^-1, S = H P H^T + R (x and P change only on success).
 *  @param model The model.
 *  @param z Measurement.
 *  @param z_size Its length (must be m).
 *  @param x State (n), updated in place.
 *  @param P Covariance (n x n), updated in place.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a wrong measurement size, the LU inverse error for a
 *          singular S, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_kalman_update(const datamunge_filter_KalmanModel* model,
                                                                const double* z, size_t z_size, double* x, double* P);

/** @brief Predict/update over a measurement sequence, recording each posterior.
 *
 *  x and P advance step by step; on an error they keep the state reached so far.
 *  @param model The model.
 *  @param z Measurements (count pointers).
 *  @param z_sizes Their lengths.
 *  @param count Number of measurements.
 *  @param x State (n), updated in place.
 *  @param P Covariance (n x n), updated in place.
 *  @param xs Receives count x n posterior means.
 *  @param Ps Receives count x n x n posterior covariances.
 *  @return As datamunge_filter_kalman_update(). */
DATAMUNGE_C_API datamunge_status datamunge_filter_kalman_filter(const datamunge_filter_KalmanModel* model,
                                                                const double* const* z, const size_t* z_sizes,
                                                                size_t count, double* x, double* P, double* xs,
                                                                double* Ps);

/** @brief Forward filter then RTS backward pass (gain C = P_filt F^T P_pred^-1).
 *  @param model The model.
 *  @param z Measurements (count pointers).
 *  @param z_sizes Their lengths.
 *  @param count Number of measurements (0 does nothing).
 *  @param x State (n), advanced through the forward pass.
 *  @param P Covariance (n x n), advanced through the forward pass.
 *  @param xf Receives count x n filtered means.
 *  @param Pf Receives count x n x n filtered covariances.
 *  @param xs Receives count x n smoothed means.
 *  @param Ps Receives count x n x n smoothed covariances.
 *  @return As datamunge_filter_kalman_update(); the LU inverse error for a singular prediction. */
DATAMUNGE_C_API datamunge_status datamunge_filter_kalman_smooth(const datamunge_filter_KalmanModel* model,
                                                                const double* const* z, const size_t* z_sizes,
                                                                size_t count, double* x, double* P, double* xf,
                                                                double* Pf, double* xs, double* Ps);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FILTER_KALMAN_FILTER_H */
