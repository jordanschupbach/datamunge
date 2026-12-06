/** @file differential_privacy.h
 *  @brief Dense per-example gradient norms and a Rényi DP-SGD accountant.
 *  C++: differential_privacy.hpp. */
#ifndef DATAMUNGE_NN_DIFFERENTIAL_PRIVACY_H
#define DATAMUNGE_NN_DIFFERENTIAL_PRIVACY_H

#include <datamunge/nn/dtype.h>
#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief Computational path for one example's weight gradient norm. */
typedef enum datamunge_nn_DenseGradNormRoute {
  DATAMUNGE_NN_DENSE_GRAD_OUTER, /**< One position, so the squared norm factors. */
  DATAMUNGE_NN_DENSE_GRAD_GRAM,  /**< Frobenius inner product of two position Gram matrices. */
  DATAMUNGE_NN_DENSE_GRAD_DIRECT /**< Form and square the weight gradient. */
} datamunge_nn_DenseGradNormRoute;

/** @brief Flattened geometry of two dense-layer operand batches. */
typedef struct datamunge_nn_DenseGradNormPlan {
  int64_t batch;     /**< Number of examples. */
  int64_t positions; /**< Positions per example after flattening the middle axes. */
  int64_t inputs;    /**< Input features per position. */
  int64_t outputs;   /**< Output features per position. */
  datamunge_nn_DenseGradNormRoute route; /**< Chosen computational path. */
} datamunge_nn_DenseGradNormPlan;

/** @brief Validate matching leading axes and flatten the positions per example.
 *  @param x_shape Layer input shape [batch, ..., inputs].
 *  @param x_rank Input rank, at least two.
 *  @param dy_shape Layer output derivative shape [batch, ..., outputs].
 *  @param dy_rank Output derivative rank, equal to x_rank.
 *  @param plan Receives flattened geometry.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_nn_dense_grad_norm_plan(
    const int64_t*                  x_shape,
    size_t                          x_rank,
    const int64_t*                  dy_shape,
    size_t                          dy_rank,
    datamunge_nn_DenseGradNormPlan* plan);

/** @brief Compute one weight-gradient norm per packed Float64 example.
 *
 *  The gradient of the loss on one example must depend only on that example.
 *  When bias is included, each feature's output gradient is summed across
 *  positions and its squared norm is added to the squared weight-gradient norm.
 *  @param plan Validated geometry from datamunge_nn_dense_grad_norm_plan().
 *  @param x Packed host input [batch, positions, inputs].
 *  @param dy Packed host output derivatives [batch, positions, outputs].
 *  @param bias Include the bias gradient.
 *  @param out Packed destination of batch doubles, disjoint from the inputs.
 *  @return DATAMUNGE_OK or an extent, allocation or numerical-kernel error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_DenseGradNormPlan plan;
 *  double norm;
 *  datamunge_nn_dense_grad_norm_plan((const int64_t[]){1, 2}, 2, (const int64_t[]){1, 1}, 2,
 * &plan); datamunge_nn_dense_per_example_grad_norms(&plan, (const double[]){3, 4}, (const
 * double[]){2}, false, &norm); // norm == 10
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_dense_per_example_grad_norms(
    const datamunge_nn_DenseGradNormPlan* plan,
    const double*                         x,
    const double*                         dy,
    bool                                  bias,
    double*                               out);

/** @brief Validate the positive clipping threshold before tensor access.
 *  @param max_norm Positive clipping norm.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_nn_clip_norm_validate(double max_norm);

/** @brief Calculate the packed clipping factors, with scalar conversion matching the tensor API.
 *  @param norms Packed host norms of the stated representation.
 *  @param count Number of norms.
 *  @param dtype Input dtype. Output is Float64 for Float64 input and Float32 otherwise.
 *  @param max_norm Positive clipping norm.
 *  @param out Packed factors, disjoint from norms. Both buffers may be NULL for zero elements.
 *  @return DATAMUNGE_OK or an argument or extent error.
 *  @par Example
 *  @code{.c}
 *  double factors[2];
 *  datamunge_nn_clip_factors((const double[]){0.0, 4.0}, 2,
 *                           DATAMUNGE_NN_FLOAT64, 1.0, factors); // {1.0, 0.25}
 *  @endcode */
DATAMUNGE_C_API datamunge_status
datamunge_nn_clip_factors(const void* norms, int64_t count, int dtype, double max_norm, void* out);

/** @brief Compute the integer-order Rényi divergence of the Poisson-subsampled Gaussian mechanism.
 *  @param q Sampling probability in [0, 1].
 *  @param noise_multiplier Positive Gaussian scale relative to sensitivity.
 *  @param order Integer Rényi order of at least 2.
 *  @param out Receives the divergence, or positive infinity if outside the representable range.
 *  @return DATAMUNGE_OK or an argument, extent or allocation error.
 *  @see datamunge_nn_dp_sgd_epsilon() */
DATAMUNGE_C_API datamunge_status
datamunge_nn_rdp_subsampled_gaussian(double q, double noise_multiplier, int64_t order, double* out);

/** @brief Classical conversion from composed Rényi divergence at the best tested order. */
typedef struct datamunge_nn_DpEpsilon {
  double  epsilon; /**< Privacy loss bound. */
  int64_t order;   /**< First minimizing order, or zero if no finite bound was found. */
} datamunge_nn_DpEpsilon;

/** @brief Minimize the classical (epsilon, delta) conversion over integer orders 2 through
 * max_order.
 *  @param q Sampling probability in [0, 1].
 *  @param noise_multiplier Positive Gaussian scale relative to sensitivity.
 *  @param steps Number of independent mechanisms composed.
 *  @param delta Failure probability in (0, 1).
 *  @param max_order Largest order evaluated, at least 2.
 *  @param out Receives the bound and minimizing order.
 *  @return DATAMUNGE_OK or an argument, extent or allocation error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_DpEpsilon result;
 *  datamunge_nn_dp_sgd_epsilon(0.01, 1.5, 100, 1e-5, 256, &result);
 *  @endcode
 *  @par References
 *  - I. Mironov, K. Talwar and L. Zhang (2019), Rényi Differential Privacy
 *    of the Sampled Gaussian Mechanism. */
DATAMUNGE_C_API datamunge_status datamunge_nn_dp_sgd_epsilon(
    double                  q,
    double                  noise_multiplier,
    int64_t                 steps,
    double                  delta,
    int64_t                 max_order,
    datamunge_nn_DpEpsilon* out);

DATAMUNGE_C_END
#endif
