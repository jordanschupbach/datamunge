/** @file ensemble_kalman_filter.h
 *  @brief Stochastic ensemble Kalman filter (perturbed observations) for
 *         x_k = f(x_{k-1}) + w (cov Q), z_k = h(x_k) + v (cov R).
 *
 *  Matrices are contiguous row-major doubles. Standard normal draws come from
 *  datamunge_random_normal() over a 32-bit Mersenne Twister (a fresh normal cache per call, as
 *  each C++ call created a new std::normal_distribution); the seeded draws therefore differ from
 *  the former std::normal_distribution stream.
 *
 *  C++: datamunge/filter/ensemble_kalman_filter.hpp wraps this API
 *  (datamunge::filter::EnsembleKalmanFilter).
 */
#ifndef DATAMUNGE_FILTER_ENSEMBLE_KALMAN_FILTER_H
#define DATAMUNGE_FILTER_ENSEMBLE_KALMAN_FILTER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/filter/vector_function.h>
#include <datamunge/random/random.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Filter state (library-allocated; release with datamunge_filter_EnsembleKalmanFilter_free()).
 *         The functions are borrowed. */
typedef struct datamunge_filter_EnsembleKalmanFilter {
  datamunge_filter_VectorFunction f; /**< Transition function. */
  datamunge_filter_VectorFunction h; /**< Observation function. */
  double* Q;              /**< n x n process covariance. */
  double* R;              /**< r_rows x r_cols measurement covariance (checked at update). */
  size_t n;               /**< Dimension of Q (the initial state size). */
  size_t r_rows;          /**< Rows of R. */
  size_t r_cols;          /**< Columns of R. */
  double** members;       /**< Ensemble members. */
  size_t* member_sizes;   /**< Their lengths (all n, unless f changed one in a failed predict). */
  size_t ensemble_size;   /**< Number of members (at least 2). */
  datamunge_random_MersenneTwister32 rng; /**< Random stream. */
} datamunge_filter_EnsembleKalmanFilter;

/** @brief Initializes @p out: every member is x0 + L0 z with L0 = cholesky(P0).L and z standard
 *         normal (n draws per member, in member order).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("EnsembleKalmanFilter: ensemble_size must be at
 *          least 2", "EnsembleKalmanFilter: Q must be n x n where n = x0.size()",
 *          "EnsembleKalmanFilter: P0 must be n x n"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_EnsembleKalmanFilter_init(
    datamunge_filter_VectorFunction f, datamunge_filter_VectorFunction h, const double* Q, size_t q_rows,
    size_t q_cols, const double* R, size_t r_rows, size_t r_cols, const double* x0, size_t n, const double* P0,
    size_t p_rows, size_t p_cols, int ensemble_size, uint32_t seed, datamunge_filter_EnsembleKalmanFilter* out);

/** @brief Deep copy of @p src (including the random state) into @p out.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_EnsembleKalmanFilter_clone(
    const datamunge_filter_EnsembleKalmanFilter* src, datamunge_filter_EnsembleKalmanFilter* out);

/** @brief Releases the arrays of @p filter and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_filter_EnsembleKalmanFilter_free(datamunge_filter_EnsembleKalmanFilter* filter);

/** @brief Forecast: each member in turn becomes f(member) + L z with L = cholesky(Q).L.
 *
 *  As in the C++ class, members are replaced one at a time: on an error the earlier members (and
 *  the failing member's f value) are kept.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (DenseMatrix messages when f changes the state
 *          size); the callback's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_EnsembleKalmanFilter_predict(
    datamunge_filter_EnsembleKalmanFilter* filter);

/** @brief Analysis with perturbed observations: K = P_xy (P_yy + R)^-1 from the ensemble sample
 *         covariances; member i += K ((z + L_R e_i) - h(member i)) (no change on error).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("EnsembleKalmanFilter::update: z size must match
 *          h(x)'s output size", DenseMatrix messages, "EnsembleKalmanFilter: members differ in size"
 *          for ragged members or observations, where the C++ code read out of bounds);
 *          DATAMUNGE_RUNTIME_ERROR for a singular P_yy + R; the callback's status;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_EnsembleKalmanFilter_update(
    datamunge_filter_EnsembleKalmanFilter* filter, const double* z, size_t z_size);

/** @brief Ensemble mean into @p out (member_sizes[0] values).
 *  @return DATAMUNGE_OK or the ragged-members DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_filter_EnsembleKalmanFilter_state(
    const datamunge_filter_EnsembleKalmanFilter* filter, double* out);

/** @brief Sample covariance (divisor ensemble_size - 1) into @p out (member_sizes[0] squared values).
 *  @return DATAMUNGE_OK, the ragged-members DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_EnsembleKalmanFilter_covariance(
    const datamunge_filter_EnsembleKalmanFilter* filter, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FILTER_ENSEMBLE_KALMAN_FILTER_H */
