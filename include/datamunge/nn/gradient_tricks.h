/** @file gradient_tricks.h
 *  @brief Straight-through estimators and custom gradient rules. C++: gradient_tricks.hpp. */
#ifndef DATAMUNGE_NN_GRADIENT_TRICKS_H
#define DATAMUNGE_NN_GRADIENT_TRICKS_H

#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Gradient estimator or transformation. */
typedef enum datamunge_nn_GradientTrick {
  DATAMUNGE_NN_GRAD_STRAIGHT, /**< Use a supplied forward value with the input's identity gradient.
                               */
  DATAMUNGE_NN_GRAD_ROUND,    /**< Round to nearest even on ties and pass the gradient through. */
  DATAMUNGE_NN_GRAD_STOCHASTIC, /**< Stochastic rounding with identity gradient. */
  DATAMUNGE_NN_GRAD_QUANTIZE,   /**< Fake quantization with a clipped straight-through gradient. */
  DATAMUNGE_NN_GRAD_REVERSE,    /**< Identity forward and multiplication by minus the scale. */
  DATAMUNGE_NN_GRAD_SCALE,      /**< Identity forward and multiplication by the scale. */
  DATAMUNGE_NN_GRAD_CLIP        /**< Identity forward and clipping of the gradient. */
} datamunge_nn_GradientTrick;

/** @brief Numeric parameters, unused fields may be zero. */
typedef struct datamunge_nn_GradientOptions {
  double  scale; /**< Quantization step or gradient scale. */
  double  low;   /**< Lower gradient clipping bound. */
  double  high;  /**< Upper gradient clipping bound. */
  int64_t qmin;  /**< Minimum quantized grid index. */
  int64_t qmax;  /**< Maximum quantized grid index. */
} datamunge_nn_GradientOptions;

/** @brief Validated rule, produced by datamunge_nn_gradient_plan(). */
typedef struct datamunge_nn_GradientPlan {
  datamunge_nn_GradientTrick kind; /**< Rule to execute. */
  const char* name;  /**< Static autograd node name, NULL for ordinary tensor composition. */
  double      scale; /**< Quantization step or signed gradient multiplier. */
  double      low;   /**< Lower backward bound for clipping or quantization. */
  double      high;  /**< Upper backward bound for clipping or quantization. */
  double      qmin;  /**< Lower value in grid units for quantization. */
  double      qmax;  /**< Upper value in grid units for quantization. */
} datamunge_nn_GradientPlan;

/** @brief Tensor operations used to realize the forward and backward maps. */
typedef enum datamunge_nn_GradientOp {
  DATAMUNGE_NN_GRAD_OP_STOP,      /**< Stop gradients through the first value. */
  DATAMUNGE_NN_GRAD_OP_DETACH,    /**< Detach the first value from its current history. */
  DATAMUNGE_NN_GRAD_OP_FLOOR,     /**< Floor the first value. */
  DATAMUNGE_NN_GRAD_OP_ROUND,     /**< Round the first value. */
  DATAMUNGE_NN_GRAD_OP_CLONE,     /**< Clone the first value. */
  DATAMUNGE_NN_GRAD_OP_UNIFORM,   /**< Draw uniform [0,1) with the first value's shape and dtype. */
  DATAMUNGE_NN_GRAD_OP_LESS,      /**< Compare first < second. */
  DATAMUNGE_NN_GRAD_OP_CAST_LIKE, /**< Cast the first value to the second value's dtype. */
  DATAMUNGE_NN_GRAD_OP_ADD,       /**< Add first and second. */
  DATAMUNGE_NN_GRAD_OP_SUBTRACT,  /**< Subtract second from first. */
  DATAMUNGE_NN_GRAD_OP_MULTIPLY,  /**< Multiply first and second. */
  DATAMUNGE_NN_GRAD_OP_DIVIDE,    /**< Divide the first value by low. */
  DATAMUNGE_NN_GRAD_OP_MULTIPLY_BY, /**< Multiply the first value by low. */
  DATAMUNGE_NN_GRAD_OP_CLIP,        /**< Clip the first value to [low, high]. */
  DATAMUNGE_NN_GRAD_OP_GE,          /**< Compare first >= low. */
  DATAMUNGE_NN_GRAD_OP_LE           /**< Compare first <= low. */
} datamunge_nn_GradientOp;

/** @brief A tensor operation over caller-owned workspace slots. */
typedef struct datamunge_nn_GradientStep {
  datamunge_nn_GradientOp op;     /**< Primitive to evaluate. */
  size_t                  dest;   /**< Destination slot to populate. */
  size_t                  first;  /**< First operand slot. */
  size_t                  second; /**< Second operand slot when used. */
  double                  low;    /**< Scalar operand or lower bound. */
  double                  high;   /**< Upper bound when clipping. */
} datamunge_nn_GradientStep;

/** @brief Total workspace size for either phase. */
enum { DATAMUNGE_NN_GRADIENT_SLOTS = 16 /**< Inputs and temporary values. */ };

/** @brief Synchronous tensor backend for a gradient plan.
 *
 *  Slot 0 holds the original input. Slot 1 holds the supplied forward value
 *  for straight-through or the incoming gradient for the backward phase.
 *  The library writes only later slots, each at most once per phase.
 *  The backend owns its values and cleans up populated slots after every call. */
typedef struct datamunge_nn_GradientBackend {
  void* user; /**< Backend workspace and optional random generator. */
  datamunge_status (*shape)(void* user, size_t slot, const int64_t** dims, size_t* rank);
  /**< Borrow shape metadata until the native call returns. */
  datamunge_status (*apply)(void* user, const datamunge_nn_GradientStep* step);
  /**< Evaluate one step, recording its gradient if requested by the backend. */
  void (*discard)(void* user, size_t slot);
  /**< Optional. Release a temporary after its last use, preserving any error. */
} datamunge_nn_GradientBackend;

/** @brief Validate options and prepare a rule for the forward or backward phase.
 *  @param kind Rule to prepare.
 *  @param options Numeric parameters used by the rule.
 *  @param out Receives the plan on success.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_GradientPlan plan;
 *  datamunge_nn_gradient_plan(DATAMUNGE_NN_GRAD_REVERSE,
 *                             (datamunge_nn_GradientOptions){.scale = 0.5}, &plan);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_gradient_plan(
    datamunge_nn_GradientTrick   kind,
    datamunge_nn_GradientOptions options,
    datamunge_nn_GradientPlan*   out);

/** @brief Evaluate a phase of a gradient rule.
 *
 *  Plans with a name use a custom gradient node. Execute their forward phase
 *  without recording their primitives, and later run their backward phase on
 *  the original input and incoming gradient. Plans without a name use ordinary
 *  differentiable tensor composition and only have a forward phase.
 *  @param plan Validated rule.
 *  @param backward Whether to evaluate the custom backward phase.
 *  @param backend Tensor callbacks and workspace of DATAMUNGE_NN_GRADIENT_SLOTS slots.
 *  @param out Receives the result slot on success.
 *  @return DATAMUNGE_OK or an argument, extent or backend error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_gradient_run(
    const datamunge_nn_GradientPlan*    plan,
    bool                                backward,
    const datamunge_nn_GradientBackend* backend,
    size_t*                             out);

DATAMUNGE_C_END
#endif
