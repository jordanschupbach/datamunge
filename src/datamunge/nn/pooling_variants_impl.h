/** @file pooling_variants_impl.h
 *  @brief Recorded Tensor primitives for native composed pooling. */
#ifndef DATAMUNGE_NN_POOLING_VARIANTS_IMPL_H
#define DATAMUNGE_NN_POOLING_VARIANTS_IMPL_H

#include <datamunge/nn/pooling_variants.h>

DATAMUNGE_C_BEGIN

/** @brief One recorded Tensor operation used by the native pooling formula. */
typedef enum PoolPrimitive {
  POOL_ABS,         /**< Absolute value of a. */
  POOL_POSITIVE,    /**< Whether a is greater than zero. */
  POOL_SAFE_ZERO,   /**< Select b where a is true, otherwise zero. */
  POOL_SAFE_ONE,    /**< Select b where a is true, otherwise one. */
  POOL_POW_SCALAR,  /**< Raise a to a scalar exponent. */
  POOL_POW,         /**< Raise a to Tensor exponent b. */
  POOL_AVERAGE,     /**< Apply regular average pooling to a. */
  POOL_SCALAR_VIEW, /**< Reshape a single-element Tensor to a scalar. */
  POOL_RECIPROCAL,  /**< Divide scalar one by a. */
  POOL_CLAMP,       /**< Take the maximum of a and its dtype-matched scalar floor. */
  POOL_MEAN_HW,     /**< Average over the two spatial axes. */
  POOL_LOG_TAPS,    /**< Collect input taps padded with the scalar and matching validity masks. */
  POOL_LOG_STACK,   /**< Stack the collected masks on the tap axis. */
  POOL_LOG_MAX,     /**< Compute the detached per-window maximum. */
  POOL_LOG_SUM,     /**< Sum on the tap axis. */
  POOL_LOG_SHAPE,   /**< Remove the retained tap axis. */
  POOL_ADD,         /**< Add the two Tensor operands. */
  POOL_SUB,         /**< Subtract b from a. */
  POOL_DIV,         /**< Divide a by b. */
  POOL_SCALE,       /**< Multiply by a scalar. */
  POOL_DIV_SCALAR,  /**< Divide by a scalar. */
  POOL_EXP,         /**< Exponentiate a. */
  POOL_LOG          /**< Natural logarithm of a. */
} PoolPrimitive;

/** @brief Slot roles shared by the native formulas and their Tensor adapter. */
enum {
  POOL_RESULT = 2, /**< Completed formula. */
  POOL_SLOTS  = 6  /**< Two input slots, result slot and three temporary slots. */
};

/** @brief Invoke one primitive and store the returned Tensor in the destination slot. */
typedef datamunge_status (
    *PoolApply)(void* user, size_t dest, PoolPrimitive op, size_t a, size_t b, double scalar);

/** @brief Validate a rank-four pooling input with the historical diagnostic. */
datamunge_status datamunge_nn_pooling_nhwc(size_t rank, const char* operation);

/** @brief Validate a fixed positive pooling exponent or inverse temperature. */
datamunge_status
datamunge_nn_pooling_positive(double value, const char* parameter, const char* operation);

/** @brief Validate that a learned GeM exponent is a scalar. */
datamunge_status datamunge_nn_pooling_gem_scalar(int64_t elements);

/** @brief Schedule the guarded power mean over input slot zero. */
datamunge_status datamunge_nn_pooling_power_formula(PoolApply apply, void* user, double exponent);

/** @brief Schedule GeM, optionally taking the exponent from input slot one. */
datamunge_status datamunge_nn_pooling_gem_formula(
    PoolApply apply,
    void*     user,
    bool      learned,
    double    exponent,
    double    epsilon);

/** @brief Schedule the stabilized log-sum-exp formula across saved window taps. */
datamunge_status datamunge_nn_pooling_log_formula(PoolApply apply, void* user, double beta);

/** @brief Call a tap visitor with a spatial slice of the prepared padded input. */
typedef datamunge_status (*PoolTap)(void* user, int64_t h0, int64_t h1, int64_t w0, int64_t w1);

/** @brief Visit taps in window row order for a validated log-sum-exp plan. */
datamunge_status datamunge_nn_pooling_log_taps(
    const datamunge_nn_PoolWindowPlan* plan,
    int64_t                            window,
    int64_t                            stride,
    PoolTap                            visit,
    void*                              user);

DATAMUNGE_C_END
#endif
