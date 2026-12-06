/** @file gradient_tricks_impl.h
 *  @brief Shared inline plans and tensor schedules for the C core and tensor adapter. */
#ifndef DATAMUNGE_NN_GRADIENT_TRICKS_IMPL_H
#define DATAMUNGE_NN_GRADIENT_TRICKS_IMPL_H

#include <datamunge/nn/gradient_tricks.h>

/** @brief Validate the native parameters and give custom rules a stable node name. */
static inline datamunge_status datamunge_nn_gradient_plan_inline(
    datamunge_nn_GradientTrick   kind,
    datamunge_nn_GradientOptions options,
    datamunge_nn_GradientPlan*   out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gradient trick: missing plan output");
  datamunge_nn_GradientPlan plan = {kind, NULL, 0, 0, 0, 0, 0};
  switch (kind) {
    case DATAMUNGE_NN_GRAD_STRAIGHT:
    case DATAMUNGE_NN_GRAD_STOCHASTIC:
      break;
    case DATAMUNGE_NN_GRAD_ROUND:
      plan.name = "RoundSTE";
      break;
    case DATAMUNGE_NN_GRAD_QUANTIZE:
      if (!(options.scale > 0))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fake_quantize: step must be positive");
      if (options.qmax < options.qmin)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fake_quantize: qmax < qmin");
      plan.name  = "FakeQuantize";
      plan.scale = options.scale;
      plan.qmin  = (double)options.qmin;
      plan.qmax  = (double)options.qmax;
      plan.low   = plan.scale * plan.qmin;
      plan.high  = plan.scale * plan.qmax;
      break;
    case DATAMUNGE_NN_GRAD_REVERSE:
      plan.name  = "GradientReversal";
      plan.scale = -options.scale;
      break;
    case DATAMUNGE_NN_GRAD_SCALE:
      plan.name  = "ScaleGradient";
      plan.scale = options.scale;
      break;
    case DATAMUNGE_NN_GRAD_CLIP:
      if (options.high < options.low)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "clip_gradient: high < low");
      plan.name = "ClipGradient";
      plan.low  = options.low;
      plan.high = options.high;
      break;
    default:
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gradient trick: unrecognized rule");
  }
  *out = plan;
  return DATAMUNGE_OK;
}

/** @brief A phase's tensor operations and first failure. */
typedef struct datamunge_nn_GradientEvaluation {
  const datamunge_nn_GradientBackend* backend; /**< Borrowed tensor workspace. */
  size_t                              next;    /**< Next free temporary slot. */
  datamunge_status                    status;  /**< First error, if any. */
} datamunge_nn_GradientEvaluation;

/** @brief Execute the next primitive in a phase. */
static inline size_t datamunge_nn_gradient_apply(
    datamunge_nn_GradientEvaluation* eval,
    datamunge_nn_GradientOp          kind,
    size_t                           first,
    size_t                           second,
    double                           low,
    double                           high) {
  if (eval->status != DATAMUNGE_OK)
    return 0;
  if (eval->next == DATAMUNGE_NN_GRADIENT_SLOTS) {
    eval->status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "gradient trick: workspace exhausted");
    return 0;
  }
  const datamunge_nn_GradientStep step = {kind, eval->next++, first, second, low, high};
  eval->status                         = eval->backend->apply(eval->backend->user, &step);
  return step.dest;
}

/** @brief Execute a primitive without scalar operands. */
static inline size_t datamunge_nn_gradient_tensor(
    datamunge_nn_GradientEvaluation* eval,
    datamunge_nn_GradientOp          kind,
    size_t                           first,
    size_t                           second) {
  return datamunge_nn_gradient_apply(eval, kind, first, second, 0, 0);
}

/** @brief Check that a straight-through value has the same shape as the input. */
static inline datamunge_status datamunge_nn_gradient_same_shape(
    const int64_t* x,
    size_t         x_rank,
    const int64_t* value,
    size_t         value_rank) {
  if (x_rank != value_rank || (x_rank && (!x || !value)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "straight_through: shape mismatch");
  for (size_t i = 0; i < x_rank; ++i)
    if (x[i] != value[i])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "straight_through: shape mismatch");
  return DATAMUNGE_OK;
}

/** @brief The straight-through composition instantiated with native or direct tensor primitives. */
#define DATAMUNGE_NN_GRADIENT_STRAIGHT_VALUE(add, stop, subtract, x, value) \
  add(x, stop(subtract(value, x)))

/** @brief Schedule addition in the caller workspace. */
#define DATAMUNGE_GRADIENT_STEP_ADD(a, b) \
  datamunge_nn_gradient_tensor(eval, DATAMUNGE_NN_GRAD_OP_ADD, a, b)
/** @brief Schedule a stop-gradient operation. */
#define DATAMUNGE_GRADIENT_STEP_STOP(a) \
  datamunge_nn_gradient_tensor(eval, DATAMUNGE_NN_GRAD_OP_STOP, a, 0)
/** @brief Schedule subtraction in the caller workspace. */
#define DATAMUNGE_GRADIENT_STEP_SUBTRACT(a, b) \
  datamunge_nn_gradient_tensor(eval, DATAMUNGE_NN_GRAD_OP_SUBTRACT, a, b)

/** @brief Execute the straight-through composition over backend slots. */
static inline size_t datamunge_nn_gradient_straight(
    datamunge_nn_GradientEvaluation* eval,
    size_t                           value) {
  if (eval->status == DATAMUNGE_OK) {
    const datamunge_nn_GradientBackend* b = eval->backend;
    size_t                              x_rank, value_rank = 0;
    const int64_t *                     x, *v = NULL;
    eval->status = b->shape(b->user, 0, &x, &x_rank);
    if (eval->status == DATAMUNGE_OK)
      eval->status = b->shape(b->user, value, &v, &value_rank);
    if (eval->status == DATAMUNGE_OK)
      eval->status = datamunge_nn_gradient_same_shape(x, x_rank, v, value_rank);
  }
  return DATAMUNGE_NN_GRADIENT_STRAIGHT_VALUE(
      DATAMUNGE_GRADIENT_STEP_ADD,
      DATAMUNGE_GRADIENT_STEP_STOP,
      DATAMUNGE_GRADIENT_STEP_SUBTRACT,
      0,
      value);
}
#undef DATAMUNGE_GRADIENT_STEP_SUBTRACT
#undef DATAMUNGE_GRADIENT_STEP_STOP
#undef DATAMUNGE_GRADIENT_STEP_ADD

/** @brief Release a completed temporary if the execution is still successful. */
static inline void datamunge_nn_gradient_discard(
    datamunge_nn_GradientEvaluation* eval,
    size_t                           slot) {
  if (eval->status == DATAMUNGE_OK && eval->backend->discard)
    eval->backend->discard(eval->backend->user, slot);
}

/** @brief Draw the stochastic rounding mask, then use the straight-through composition. */
static inline size_t datamunge_nn_gradient_stochastic(datamunge_nn_GradientEvaluation* eval) {
  const size_t detached = datamunge_nn_gradient_tensor(eval, DATAMUNGE_NN_GRAD_OP_DETACH, 0, 0);
  const size_t lower = datamunge_nn_gradient_tensor(eval, DATAMUNGE_NN_GRAD_OP_FLOOR, detached, 0);
  const size_t fraction =
      datamunge_nn_gradient_tensor(eval, DATAMUNGE_NN_GRAD_OP_SUBTRACT, detached, lower);
  datamunge_nn_gradient_discard(eval, detached);
  const size_t uniform = datamunge_nn_gradient_tensor(eval, DATAMUNGE_NN_GRAD_OP_UNIFORM, 0, 0);
  const size_t compare =
      datamunge_nn_gradient_tensor(eval, DATAMUNGE_NN_GRAD_OP_LESS, uniform, fraction);
  const size_t offset =
      datamunge_nn_gradient_tensor(eval, DATAMUNGE_NN_GRAD_OP_CAST_LIKE, compare, 0);
  datamunge_nn_gradient_discard(eval, compare);
  datamunge_nn_gradient_discard(eval, uniform);
  datamunge_nn_gradient_discard(eval, fraction);
  const size_t rounded =
      datamunge_nn_gradient_tensor(eval, DATAMUNGE_NN_GRAD_OP_ADD, lower, offset);
  return datamunge_nn_gradient_straight(eval, rounded);
}

/** @brief Evaluate a rule's forward tensor operations. */
static inline size_t datamunge_nn_gradient_forward(
    datamunge_nn_GradientEvaluation* eval,
    const datamunge_nn_GradientPlan* plan) {
  switch (plan->kind) {
    case DATAMUNGE_NN_GRAD_STRAIGHT:
      return datamunge_nn_gradient_straight(eval, 1);
    case DATAMUNGE_NN_GRAD_STOCHASTIC:
      return datamunge_nn_gradient_stochastic(eval);
    case DATAMUNGE_NN_GRAD_ROUND:
      return datamunge_nn_gradient_tensor(eval, DATAMUNGE_NN_GRAD_OP_ROUND, 0, 0);
    case DATAMUNGE_NN_GRAD_QUANTIZE: {
      const size_t scaled =
          datamunge_nn_gradient_apply(eval, DATAMUNGE_NN_GRAD_OP_DIVIDE, 0, 0, plan->scale, 0);
      const size_t rounded =
          datamunge_nn_gradient_tensor(eval, DATAMUNGE_NN_GRAD_OP_ROUND, scaled, 0);
      const size_t clipped = datamunge_nn_gradient_apply(
          eval, DATAMUNGE_NN_GRAD_OP_CLIP, rounded, 0, plan->qmin, plan->qmax);
      return datamunge_nn_gradient_apply(
          eval, DATAMUNGE_NN_GRAD_OP_MULTIPLY_BY, clipped, 0, plan->scale, 0);
    }
    case DATAMUNGE_NN_GRAD_REVERSE:
    case DATAMUNGE_NN_GRAD_SCALE:
    case DATAMUNGE_NN_GRAD_CLIP:
      return datamunge_nn_gradient_tensor(eval, DATAMUNGE_NN_GRAD_OP_CLONE, 0, 0);
  }
  eval->status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gradient trick: unrecognized rule");
  return 0;
}

/** @brief Evaluate one named rule's gradient on slot 1. */
static inline size_t datamunge_nn_gradient_backward(
    datamunge_nn_GradientEvaluation* eval,
    const datamunge_nn_GradientPlan* plan) {
  switch (plan->kind) {
    case DATAMUNGE_NN_GRAD_ROUND:
      return 1;
    case DATAMUNGE_NN_GRAD_REVERSE:
    case DATAMUNGE_NN_GRAD_SCALE:
      return datamunge_nn_gradient_apply(
          eval, DATAMUNGE_NN_GRAD_OP_MULTIPLY_BY, 1, 0, plan->scale, 0);
    case DATAMUNGE_NN_GRAD_CLIP:
      return datamunge_nn_gradient_apply(
          eval, DATAMUNGE_NN_GRAD_OP_CLIP, 1, 0, plan->low, plan->high);
    case DATAMUNGE_NN_GRAD_QUANTIZE: {
      const size_t upper =
          datamunge_nn_gradient_apply(eval, DATAMUNGE_NN_GRAD_OP_LE, 0, 0, plan->high, 0);
      const size_t upper_mask =
          datamunge_nn_gradient_tensor(eval, DATAMUNGE_NN_GRAD_OP_CAST_LIKE, upper, 1);
      const size_t lower =
          datamunge_nn_gradient_apply(eval, DATAMUNGE_NN_GRAD_OP_GE, 0, 0, plan->low, 0);
      const size_t lower_mask =
          datamunge_nn_gradient_tensor(eval, DATAMUNGE_NN_GRAD_OP_CAST_LIKE, lower, 1);
      const size_t inside =
          datamunge_nn_gradient_tensor(eval, DATAMUNGE_NN_GRAD_OP_MULTIPLY, lower_mask, upper_mask);
      return datamunge_nn_gradient_tensor(eval, DATAMUNGE_NN_GRAD_OP_MULTIPLY, 1, inside);
    }
    default:
      eval->status =
          datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gradient trick: no custom backward rule");
      return 0;
  }
}

/** @brief Execute native tensor primitives using synchronous borrowed callbacks. */
static inline datamunge_status datamunge_nn_gradient_run_inline(
    const datamunge_nn_GradientPlan*    plan,
    bool                                gradient,
    const datamunge_nn_GradientBackend* backend,
    size_t*                             out) {
  if (!plan || !backend || !backend->apply || !backend->shape || !out)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "gradient trick: missing plan, backend or output");
  datamunge_nn_GradientEvaluation eval   = {backend, 2, DATAMUNGE_OK};
  const size_t                    result = gradient ? datamunge_nn_gradient_backward(&eval, plan)
                                                    : datamunge_nn_gradient_forward(&eval, plan);
  if (eval.status == DATAMUNGE_OK)
    *out = result;
  return eval.status;
}

#endif
