/** @file extended_kalman_filter.h
 *  @brief Extended Kalman filter for x_k = f(x_{k-1}) + w (cov Q), z_k = h(x_k) + v (cov R),
 *         linearized by central-difference Jacobians about the current estimate.
 *
 *  Matrices are contiguous row-major doubles. Every product, sum and LU inverse goes through the
 *  dense kernels in the order of the C++ expressions they replace, with the C++ DenseMatrix error
 *  messages.
 *
 *  C++: datamunge/filter/extended_kalman_filter.hpp wraps this API
 *  (datamunge::filter::ExtendedKalmanFilter).
 */
#ifndef DATAMUNGE_FILTER_EXTENDED_KALMAN_FILTER_H
#define DATAMUNGE_FILTER_EXTENDED_KALMAN_FILTER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/filter/vector_function.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Central-difference Jacobian of @p fn at @p x (@p n values) with step @p h:
 *         J(i, j) = (f(x + h e_j)_i - f(x - h e_j)_i) / (2 h), where m = |f(x)|.
 *  @param fn The function (evaluated 1 + 2n times, in the order f(x), then f(x + h e_j),
 *         f(x - h e_j) for each j).
 *  @param x The point.  @param n Its length.  @param h The step.
 *  @param J Receives the m x n row-major Jacobian (datamunge_alloc; release with datamunge_free).
 *  @param m Receives its row count.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("numerical_jacobian: function output size
 *          changed" when a perturbed value is shorter than f(x)); the callback's status;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_numerical_jacobian(const datamunge_filter_VectorFunction* fn,
                                                                     const double* x, size_t n, double h, double** J,
                                                                     size_t* m);

/** @brief Filter state (library-allocated copies; release with
 *         datamunge_filter_ExtendedKalmanFilter_free()). The functions are borrowed. */
typedef struct datamunge_filter_ExtendedKalmanFilter {
  datamunge_filter_VectorFunction f; /**< Transition function. */
  datamunge_filter_VectorFunction h; /**< Observation function. */
  double* Q;            /**< n x n process covariance. */
  double* R;            /**< r_rows x r_cols measurement covariance (checked at update). */
  double* x;            /**< State (x_size values). */
  double* P;            /**< n x n covariance. */
  size_t n;             /**< Dimension of Q and P. */
  size_t r_rows;        /**< Rows of R. */
  size_t r_cols;        /**< Columns of R. */
  size_t x_size;        /**< Length of x (n, unless f changed it in a failed predict). */
  double jacobian_step; /**< Central-difference step. */
} datamunge_filter_ExtendedKalmanFilter;

/** @brief Initializes @p out, copying Q, R, x0 and P0.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ExtendedKalmanFilter: Q must be n x n where n =
 *          x0.size()", "ExtendedKalmanFilter: P0 must be n x n", "ExtendedKalmanFilter: jacobian_step
 *          must be positive"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_ExtendedKalmanFilter_init(
    datamunge_filter_VectorFunction f, datamunge_filter_VectorFunction h, const double* Q, size_t q_rows,
    size_t q_cols, const double* R, size_t r_rows, size_t r_cols, const double* x0, size_t n, const double* P0,
    size_t p_rows, size_t p_cols, double jacobian_step, datamunge_filter_ExtendedKalmanFilter* out);

/** @brief Deep copy of @p src into @p out (same borrowed functions).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_ExtendedKalmanFilter_clone(
    const datamunge_filter_ExtendedKalmanFilter* src, datamunge_filter_ExtendedKalmanFilter* out);

/** @brief Releases the arrays of @p filter and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_filter_ExtendedKalmanFilter_free(datamunge_filter_ExtendedKalmanFilter* filter);

/** @brief Time update: F = Jacobian of f at x, x = f(x), then P = F P F^T + Q.
 *
 *  As in the C++ class, x is replaced before P is computed, so a shape error in P (f changed the
 *  state size) leaves the new x with the old P.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (DenseMatrix shape messages, or
 *          "numerical_jacobian: function output size changed"); the callback's status;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_ExtendedKalmanFilter_predict(
    datamunge_filter_ExtendedKalmanFilter* filter);

/** @brief Measurement update with H = Jacobian of h at x, K = P H^T (H P H^T + R)^-1 (x and P change
 *         only on success).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ExtendedKalmanFilter::update: z size must match
 *          h(x)'s output size", DenseMatrix shape messages); DATAMUNGE_RUNTIME_ERROR for a singular
 *          innovation covariance; the callback's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_ExtendedKalmanFilter_update(
    datamunge_filter_ExtendedKalmanFilter* filter, const double* z, size_t z_size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FILTER_EXTENDED_KALMAN_FILTER_H */
