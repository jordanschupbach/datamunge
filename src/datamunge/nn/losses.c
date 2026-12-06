/** @file losses.c
 *  @brief Validation and differentiable loss formulas over caller-provided tensors. */
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/nn/losses.h>
#include <inttypes.h>
#include <stdbool.h>

/** @brief Allocate the next temporary slot and preserve the first failure. */
typedef struct Formula {
  const datamunge_nn_LossBackend* backend; /**< Caller's tensor primitives and workspace. */
  size_t                          next;    /**< Next free temporary slot. */
  datamunge_status                status;  /**< First validation or callback error. */
} Formula;

/** @brief Borrowed shape metadata from a tensor slot. */
typedef struct Shape {
  const int64_t* dims; /**< Dimensions in tensor order. */
  size_t         rank; /**< Number of dimensions. */
} Shape;

/** @brief Schedule a tensor primitive only while the formula succeeds. */
static size_t step(Formula* f, datamunge_nn_LossStep op) {
  if (f->status != DATAMUNGE_OK)
    return 0;
  if (f->next == DATAMUNGE_NN_LOSS_SLOTS) {
    f->status = datamunge_error(DATAMUNGE_LOGIC_ERROR, "loss: exhausted intermediate slots");
    return 0;
  }
  const size_t slot = f->next++;
  f->status         = f->backend->apply(f->backend->user, slot, op);
  return slot;
}

/** @brief Release unused intermediate values when the backend supports early retirement. */
static void discard(Formula* f, size_t begin, size_t end) {
  if (f->status == DATAMUNGE_OK && f->backend->discard)
    while (end > begin)
      f->backend->discard(f->backend->user, --end);
}

/** @brief Release a temporary without discarding a caller input. */
static void discard_value(Formula* f, size_t slot) {
  if (slot >= 4)
    discard(f, slot, slot + 1);
}

/** @brief Schedule a unary primitive. */
#define UNARY(f, op, a) step(f, (datamunge_nn_LossStep){DATAMUNGE_NN_LOSS_OP_##op, a, 0, 0, 0, 0})
/** @brief Schedule a binary primitive. */
#define BINARY(f, op, a, b) \
  step(f, (datamunge_nn_LossStep){DATAMUNGE_NN_LOSS_OP_##op, a, b, 0, 0, 0})
/** @brief Schedule a primitive with a scalar operand. */
#define NUMBER(f, op, a, n) \
  step(f, (datamunge_nn_LossStep){DATAMUNGE_NN_LOSS_OP_##op, a, 0, 0, 0, n})
/** @brief Schedule a primitive along one axis. */
#define AXIS(f, op, a, i) step(f, (datamunge_nn_LossStep){DATAMUNGE_NN_LOSS_OP_##op, a, 0, 0, i, 0})

/** @brief Query a tensor slot without superseding a previous failure. */
static Shape shape(Formula* f, size_t slot) {
  Shape s = {0};
  if (f->status == DATAMUNGE_OK) {
    f->status = f->backend->shape(f->backend->user, slot, &s.dims, &s.rank);
    if (f->status == DATAMUNGE_OK &&
        ((s.rank && !s.dims) || s.rank > INT64_MAX || s.rank > SIZE_MAX / sizeof(*s.dims)))
      f->status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "loss: invalid backend shape");
  }
  return s;
}

/** @brief Write dimensions in the same form as the tensor API. */
static void append_shape(datamunge_text_buffer* buffer, Shape s) {
  datamunge_text_append(buffer, datamunge_text_of("["));
  for (size_t i = 0; i < s.rank; ++i)
    datamunge_text_appendf(buffer, "%s%" PRId64, i ? ", " : "", s.dims[i]);
  datamunge_text_append(buffer, datamunge_text_of("]"));
}

/** @brief Return the legacy shape diagnostics for dense and sparse cross-entropy. */
static datamunge_status shape_error(bool sparse, Shape logits, Shape targets) {
  datamunge_text_buffer buffer = {0};
  if (sparse) {
    datamunge_text_append(&buffer, datamunge_text_of("sparse_softmax_cross_entropy: labels "));
    append_shape(&buffer, targets);
    datamunge_text_append(&buffer, datamunge_text_of(" must have one axis fewer than logits "));
    append_shape(&buffer, logits);
  } else {
    datamunge_text_append(&buffer, datamunge_text_of("softmax_cross_entropy: shapes "));
    append_shape(&buffer, logits);
    datamunge_text_append(&buffer, datamunge_text_of(" and "));
    append_shape(&buffer, targets);
    datamunge_text_append(&buffer, datamunge_text_of(" differ"));
  }
  char* message;
  DATAMUNGE_TRY(datamunge_text_take(&buffer, &message));
  const datamunge_status status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message);
  datamunge_free(message);
  return status;
}

/** @brief Apply the selected reduction to the supplied slot. */
static size_t reduce(Formula* f, size_t values, int reduction) {
  if (reduction == DATAMUNGE_NN_REDUCTION_MEAN)
    return UNARY(f, MEAN, values);
  if (reduction == DATAMUNGE_NN_REDUCTION_SUM)
    return UNARY(f, SUM, values);
  return values;
}

/** @brief Compute dense cross-entropy and optionally smooth the targets. */
static size_t softmax(Formula* f, size_t target, double smoothing, int64_t axis) {
  const Shape logits = shape(f, 0);
  const Shape labels = shape(f, target);
  if (f->status != DATAMUNGE_OK)
    return 0;
  if (logits.rank != labels.rank ||
      (logits.rank && memcmp(logits.dims, labels.dims, logits.rank * sizeof(*logits.dims)))) {
    f->status = shape_error(false, logits, labels);
    return 0;
  }
  if (!(smoothing >= 0 && smoothing < 1)) {
    f->status = datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "softmax_cross_entropy: label_smoothing must be in [0, 1)");
    return 0;
  }
  size_t t = BINARY(f, CAST_LIKE, target, 0);
  discard_value(f, target);
  if (smoothing > 0 && f->status == DATAMUNGE_OK) {
    const int64_t rank   = (int64_t)logits.rank;
    const int64_t normal = axis < 0 ? axis + rank : axis;
    if (normal < 0 || normal >= rank) {
      f->status = datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT,
          "Tensor::size: axis %" PRId64 " out of range for rank %" PRId64,
          axis,
          rank);
      return 0;
    }
    const size_t scaled   = NUMBER(f, SCALE, t, 1.0 - smoothing);
    const size_t smoothed = NUMBER(f, ADD_NUMBER, scaled, smoothing / (double)logits.dims[normal]);
    discard(f, t, smoothed);
    t = smoothed;
  }
  const size_t logp     = AXIS(f, LOG_SOFTMAX, 0, axis);
  const size_t weighted = BINARY(f, MULTIPLY, t, logp);
  discard_value(f, logp);
  discard_value(f, t);
  const size_t totals = AXIS(f, SUM_AXIS, weighted, axis);
  discard_value(f, weighted);
  const size_t result = UNARY(f, NEGATE, totals);
  discard_value(f, totals);
  return result;
}

/** @brief Build one-hot targets with the logit's dtype before computing cross-entropy. */
static size_t sparse(Formula* f, double smoothing) {
  const Shape logits = shape(f, 0);
  const Shape labels = shape(f, 1);
  if (f->status != DATAMUNGE_OK)
    return 0;
  if (!logits.rank || logits.rank - 1 != labels.rank) {
    f->status = shape_error(true, logits, labels);
    return 0;
  }
  const size_t targets = step(
      f,
      (datamunge_nn_LossStep){.op      = DATAMUNGE_NN_LOSS_OP_ONE_HOT,
                              .a       = 1,
                              .b       = 0,
                              .integer = logits.dims[logits.rank - 1]});
  return softmax(f, targets, smoothing, -1);
}

/** @brief Stable binary cross-entropy using the positive and negative logit branches. */
static size_t sigmoid(Formula* f) {
  const size_t y         = BINARY(f, CAST_LIKE, 1, 0);
  const size_t positive  = UNARY(f, NONNEGATIVE, 0);
  const size_t negative  = UNARY(f, NEGATE, 0);
  const size_t magnitude = step(
      f,
      (datamunge_nn_LossStep){
          .op = DATAMUNGE_NN_LOSS_OP_WHERE, .a = positive, .b = negative, .c = 0});
  discard(f, negative, magnitude);
  const size_t product       = BINARY(f, MULTIPLY, 0, y);
  const size_t negative_term = UNARY(f, NEGATE, product);
  const size_t complement    = NUMBER(f, NUMBER_SUB, y, 1.0);
  const size_t positive_term = BINARY(f, MULTIPLY, 0, complement);
  const size_t linear        = step(
      f,
      (datamunge_nn_LossStep){
                 .op = DATAMUNGE_NN_LOSS_OP_WHERE, .a = positive, .b = positive_term, .c = negative_term});
  discard(f, product, linear);
  const size_t ex       = UNARY(f, EXP, magnitude);
  const size_t log_term = UNARY(f, LOG1P, ex);
  const size_t result   = BINARY(f, ADD, linear, log_term);
  return result;
}

/** @brief Quadratic Huber penalty with a linear tail. */
static size_t huber(Formula* f, size_t error, double delta) {
  if (f->status == DATAMUNGE_OK && !(delta > 0))
    f->status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "huber: delta must be positive");
  const size_t d         = UNARY(f, ABS, error);
  const size_t q         = NUMBER(f, MINIMUM, d, delta);
  const size_t tail      = BINARY(f, SUBTRACT, d, q);
  const size_t linear    = NUMBER(f, SCALE, tail, delta);
  const size_t q2        = UNARY(f, SQUARE, q);
  const size_t quadratic = NUMBER(f, SCALE, q2, 0.5);
  const size_t result    = BINARY(f, ADD, quadratic, linear);
  discard(f, d, result);
  return result;
}

/** @brief Elementwise KL(q || p) for Gaussian means and log variances. */
static size_t gaussian(Formula* f) {
  const size_t var_p    = UNARY(f, EXP, 3);
  const size_t d2       = BINARY(f, SQUARE_DIFF, 0, 2);
  const size_t var_q    = UNARY(f, EXP, 1);
  const size_t num      = BINARY(f, ADD, var_q, d2);
  const size_t ratio    = BINARY(f, DIVIDE, num, var_p);
  const size_t lv       = BINARY(f, SUBTRACT, 3, 1);
  const size_t total    = BINARY(f, ADD, lv, ratio);
  const size_t centered = NUMBER(f, SUB_NUMBER, total, 1.0);
  return NUMBER(f, SCALE, centered, 0.5);
}

/** @brief Elementwise KL(q || standard normal). */
static size_t standard(Formula* f) {
  const size_t mu2      = UNARY(f, SQUARE, 0);
  const size_t var      = UNARY(f, EXP, 1);
  const size_t total    = BINARY(f, ADD, var, mu2);
  const size_t centered = NUMBER(f, SUB_NUMBER, total, 1.0);
  const size_t result   = BINARY(f, SUBTRACT, centered, 1);
  return NUMBER(f, SCALE, result, 0.5);
}

/** @brief Dispatch the canonical formula and apply the documented reduction. */
static size_t
evaluate(Formula* f, datamunge_nn_Loss loss, int reduction, double parameter, int64_t axis) {
  size_t values = 0;
  switch (loss) {
    case DATAMUNGE_NN_LOSS_REDUCE:
      break;
    case DATAMUNGE_NN_LOSS_SOFTMAX:
      values = softmax(f, 1, parameter, axis);
      break;
    case DATAMUNGE_NN_LOSS_SPARSE:
      values = sparse(f, parameter);
      break;
    case DATAMUNGE_NN_LOSS_SIGMOID:
      values = sigmoid(f);
      break;
    case DATAMUNGE_NN_LOSS_MSE:
      values = BINARY(f, SQUARE_DIFF, 0, 1);
      break;
    case DATAMUNGE_NN_LOSS_MAE:
      values = UNARY(f, ABS, BINARY(f, SUBTRACT, 0, 1));
      break;
    case DATAMUNGE_NN_LOSS_HUBER:
      return huber(f, 0, parameter);
    case DATAMUNGE_NN_LOSS_HUBER_PAIR:
      values = huber(f, BINARY(f, SUBTRACT, 0, 1), parameter);
      break;
    case DATAMUNGE_NN_LOSS_KL_GAUSSIAN:
      return gaussian(f);
    case DATAMUNGE_NN_LOSS_KL_STANDARD:
      return standard(f);
    case DATAMUNGE_NN_LOSS_HINGE: {
      const size_t y      = BINARY(f, CAST_LIKE, 1, 0);
      const size_t margin = BINARY(f, MULTIPLY, y, 0);
      values              = UNARY(f, RELU, NUMBER(f, NUMBER_SUB, margin, 1.0));
      break;
    }
    default:
      f->status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "loss: unrecognized formula");
      break;
  }
  return reduce(f, values, reduction);
}

datamunge_status datamunge_nn_loss(
    datamunge_nn_Loss               loss,
    const datamunge_nn_LossBackend* backend,
    int                             reduction,
    double                          parameter,
    int64_t                         axis,
    size_t*                         out) {
  if (!backend || !backend->apply || !backend->shape || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "loss: missing backend or output");
  Formula      formula = {backend, 4, DATAMUNGE_OK};
  const size_t result  = evaluate(&formula, loss, reduction, parameter, axis);
  if (formula.status == DATAMUNGE_OK)
    *out = result;
  return formula.status;
}
