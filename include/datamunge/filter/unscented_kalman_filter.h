/** @file unscented_kalman_filter.h
 *  @brief Unscented Kalman filter (scaled unscented transform, 2n + 1 sigma points) for
 *         x_k = f(x_{k-1}) + w (cov Q), z_k = h(x_k) + v (cov R).
 *
 *  Matrices are contiguous row-major doubles; products, sums, the Cholesky factor and the LU
 *  inverse go through the dense kernels in the order of the C++ expressions they replace, with the
 *  C++ DenseMatrix error messages.
 *
 *  C++: datamunge/filter/unscented_kalman_filter.hpp wraps this API
 *  (datamunge::filter::UnscentedKalmanFilter).
 */
#ifndef DATAMUNGE_FILTER_UNSCENTED_KALMAN_FILTER_H
#define DATAMUNGE_FILTER_UNSCENTED_KALMAN_FILTER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/filter/vector_function.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Filter state (library-allocated copies; release with
 *         datamunge_filter_UnscentedKalmanFilter_free()). The functions are borrowed. */
typedef struct datamunge_filter_UnscentedKalmanFilter {
  datamunge_filter_VectorFunction f; /**< Transition function. */
  datamunge_filter_VectorFunction h; /**< Observation function. */
  double* Q;     /**< n x n process covariance. */
  double* R;     /**< r_rows x r_cols measurement covariance (checked at update). */
  double* x;     /**< State (x_size values). */
  double* P;     /**< n x n covariance. */
  size_t n;      /**< Initial state dimension (sizes Q, P and the sigma-point set). */
  size_t r_rows; /**< Rows of R. */
  size_t r_cols; /**< Columns of R. */
  size_t x_size; /**< Length of x (n, unless f changed it in a failed step). */
  double alpha;  /**< Sigma-point spread. */
  double beta;   /**< Prior-distribution parameter (2 is optimal for Gaussians). */
  double kappa;  /**< Secondary scaling parameter. */
} datamunge_filter_UnscentedKalmanFilter;

/** @brief Initializes @p out, copying Q, R, x0 and P0.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("UnscentedKalmanFilter: Q must be n x n where n =
 *          x0.size()", "UnscentedKalmanFilter: P0 must be n x n", "UnscentedKalmanFilter: alpha must
 *          be positive"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_UnscentedKalmanFilter_init(
    datamunge_filter_VectorFunction f, datamunge_filter_VectorFunction h, const double* Q, size_t q_rows,
    size_t q_cols, const double* R, size_t r_rows, size_t r_cols, const double* x0, size_t n, const double* P0,
    size_t p_rows, size_t p_cols, double alpha, double beta, double kappa,
    datamunge_filter_UnscentedKalmanFilter* out);

/** @brief Deep copy of @p src into @p out (same borrowed functions).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_UnscentedKalmanFilter_clone(
    const datamunge_filter_UnscentedKalmanFilter* src, datamunge_filter_UnscentedKalmanFilter* out);

/** @brief Releases the arrays of @p filter and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_filter_UnscentedKalmanFilter_free(datamunge_filter_UnscentedKalmanFilter* filter);

/** @brief Time update: propagate the sigma points of (x, P) through f; x = weighted mean, then
 *         P = weighted covariance + Q (x is replaced before P, as in the C++ class).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (DenseMatrix messages, or
 *          "UnscentedKalmanFilter: members differ in size" for ragged function values or a state
 *          shorter than n, where the C++ code read out of bounds); the callback's status;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_UnscentedKalmanFilter_predict(
    datamunge_filter_UnscentedKalmanFilter* filter);

/** @brief Measurement update with K = P_xz P_zz^-1; x += K (z - z_pred) is committed before
 *         P = P - K P_zz K^T (as in the C++ class).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("UnscentedKalmanFilter::update: z size must
 *          match h(x)'s output size", DenseMatrix messages, ragged values as for predict);
 *          DATAMUNGE_RUNTIME_ERROR for a singular P_zz; the callback's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_UnscentedKalmanFilter_update(
    datamunge_filter_UnscentedKalmanFilter* filter, const double* z, size_t z_size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FILTER_UNSCENTED_KALMAN_FILTER_H */
