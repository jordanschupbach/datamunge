/** @file dropout_variants.c
 *  @brief Canonical dropout validation, mask geometry and ordered arithmetic. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/dropout_variants.h>
#include <datamunge/nn/shape.h>
#include <math.h>

/** @brief Number of static steps in a dropout expression. */
#define STEP_COUNT(array) (sizeof(array) / sizeof(*(array)))

/** @brief Gaussian dropout multiplies by the sampled noise. */
static const datamunge_nn_DropoutStep gaussian[] = {
    {DATAMUNGE_NN_MULTIPLY, DATAMUNGE_NN_DROPOUT_INPUT, DATAMUNGE_NN_DROPOUT_MASK}};

/** @brief Alpha dropout evaluates each rounded operation of the SELU correction. */
static const datamunge_nn_DropoutStep alpha[] = {
    {DATAMUNGE_NN_MULTIPLY, DATAMUNGE_NN_DROPOUT_INPUT, DATAMUNGE_NN_DROPOUT_MASK},
    {DATAMUNGE_NN_SUBTRACT, DATAMUNGE_NN_DROPOUT_SCALAR, DATAMUNGE_NN_DROPOUT_MASK},
    {DATAMUNGE_NN_MULTIPLY, DATAMUNGE_NN_DROPOUT_FIRST_RESULT + 1, DATAMUNGE_NN_DROPOUT_SCALAR + 1},
    {DATAMUNGE_NN_ADD, DATAMUNGE_NN_DROPOUT_FIRST_RESULT, DATAMUNGE_NN_DROPOUT_FIRST_RESULT + 2},
    {DATAMUNGE_NN_MULTIPLY, DATAMUNGE_NN_DROPOUT_FIRST_RESULT + 3, DATAMUNGE_NN_DROPOUT_SCALAR + 2},
    {DATAMUNGE_NN_ADD, DATAMUNGE_NN_DROPOUT_FIRST_RESULT + 4, DATAMUNGE_NN_DROPOUT_SCALAR + 3}};

/** @brief Inverted dropout uses a product followed by division by the keep probability. */
static const datamunge_nn_DropoutStep inverted[] = {
    {DATAMUNGE_NN_MULTIPLY, DATAMUNGE_NN_DROPOUT_INPUT, DATAMUNGE_NN_DROPOUT_MASK},
    {DATAMUNGE_NN_DIVIDE, DATAMUNGE_NN_DROPOUT_FIRST_RESULT, DATAMUNGE_NN_DROPOUT_SCALAR}};

/** @brief Names used in the rate diagnostics of the public C++ entry points. */
static const char* const variant_names[] = {
    "gaussian_dropout",
    "alpha_dropout",
    "spatial_dropout",
    "drop_path"};

datamunge_status datamunge_nn_dropout_plan(
    datamunge_nn_DropoutVariant variant,
    double                      rate,
    bool                        training,
    int64_t                     rank,
    datamunge_nn_DropoutPlan*   out) {
  if ((unsigned)variant >= STEP_COUNT(variant_names) || !out)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "dropout: missing plan destination or unknown variant");
  if (!(rate >= 0 && rate < 1))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "%s: rate must be in [0, 1)", variant_names[variant]);
  if (datamunge_nn_dropout_bypassed(variant, rate, training, rank)) {
    *out = (datamunge_nn_DropoutPlan){.distribution = DATAMUNGE_NN_BERNOULLI, .first = 1.0 - rate};
    return DATAMUNGE_OK;
  }
  if (rank < 0)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Tensor: use of an undefined tensor");
  if (variant == DATAMUNGE_NN_SPATIAL_DROPOUT && rank < 2)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "spatial_dropout: input needs rank >= 2 (batch first, channels last)");
  if (variant == DATAMUNGE_NN_DROP_PATH && rank < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "drop_path: input needs rank >= 1");

  datamunge_nn_DropoutPlan plan = {
      .active = true, .distribution = DATAMUNGE_NN_BERNOULLI, .first = 1.0 - rate};
  const double keep = plan.first;
  switch (variant) {
    case DATAMUNGE_NN_GAUSSIAN_DROPOUT:
      plan.distribution = DATAMUNGE_NN_NORMAL;
      plan.first        = 1.0;
      plan.second       = sqrt(rate / keep);
      plan.steps        = gaussian;
      plan.size         = STEP_COUNT(gaussian);
      break;
    case DATAMUNGE_NN_ALPHA_DROPOUT: {
      const double          alpha_value = 1.6732632423543772848170429916717;
      const double          scale       = 1.0507009873554804934193349852946;
      const double          saturation  = -scale * alpha_value;
      const volatile double variance    = rate * saturation * saturation;
      const double          a           = 1.0 / sqrt(keep * (1.0 + variance));
      plan.scalars[0]                   = 1.0;
      plan.scalars[1]                   = saturation;
      plan.scalars[2]                   = a;
      plan.scalars[3]                   = -a * rate * saturation;
      plan.steps                        = alpha;
      plan.size                         = STEP_COUNT(alpha);
      break;
    }
    case DATAMUNGE_NN_SPATIAL_DROPOUT:
    case DATAMUNGE_NN_DROP_PATH:
      plan.sharing    = variant == DATAMUNGE_NN_SPATIAL_DROPOUT ? DATAMUNGE_NN_DROPOUT_BATCH_CHANNEL
                                                                : DATAMUNGE_NN_DROPOUT_BATCH;
      plan.scalars[0] = keep;
      plan.steps      = inverted;
      plan.size       = STEP_COUNT(inverted);
      break;
  }
  *out = plan;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_dropout_mask_shape(
    const datamunge_nn_DropoutPlan* plan,
    const int64_t*                  shape,
    size_t                          rank,
    int64_t*                        out) {
  if (!plan || (rank && (!shape || !out)) ||
      (plan->sharing == DATAMUNGE_NN_DROPOUT_BATCH_CHANNEL && rank < 2) ||
      (plan->sharing == DATAMUNGE_NN_DROPOUT_BATCH && rank < 1))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "dropout: missing or incompatible mask shape");
  for (size_t axis = 0; axis < rank; ++axis) {
    const bool shared = plan->sharing != DATAMUNGE_NN_DROPOUT_ALL_AXES && axis != 0 &&
                        (plan->sharing == DATAMUNGE_NN_DROPOUT_BATCH || axis != rank - 1);
    out[axis] = shared ? 1 : shape[axis];
  }
  return DATAMUNGE_OK;
}

/** @brief Width of a batch's packed span and number of independent channels. */
typedef struct MaskLayout {
  size_t samples;   /**< Number of random draws. */
  size_t per_batch; /**< Elements of one example, or zero for elementwise masks. */
  size_t channels;  /**< Independent draws in one example. */
} MaskLayout;

/** @brief Calculate the number of draws even when a shared axis makes the output empty. */
static datamunge_status mask_layout(
    const datamunge_nn_DropoutPlan* plan,
    const int64_t*                  shape,
    size_t                          rank,
    size_t                          count,
    MaskLayout*                     out) {
  *out = (MaskLayout){.samples = count};
  if (plan->sharing == DATAMUNGE_NN_DROPOUT_ALL_AXES)
    return DATAMUNGE_OK;
  const int64_t channels =
      plan->sharing == DATAMUNGE_NN_DROPOUT_BATCH_CHANNEL ? shape[rank - 1] : 1;
  const int64_t grouped[] = {shape[0], channels};
  int64_t       samples   = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel(grouped, 2, &samples));
  if ((uint64_t)samples > SIZE_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "dropout: mask extent overflows size_t");
  out->samples   = (size_t)samples;
  out->channels  = (size_t)channels;
  out->per_batch = count ? count / (size_t)shape[0] : 0;
  return DATAMUNGE_OK;
}

/** @brief Convert a packed input index to the corresponding draw. */
static size_t mask_index(MaskLayout layout, size_t index) {
  return layout.per_batch ? (index / layout.per_batch) * layout.channels + index % layout.channels
                          : index;
}

/** @brief Evaluate one floating sequence for each packed input element, casting scalars once. */
#define APPLY_STEPS(T)                                                                          \
  do {                                                                                          \
    const T* x = input;                                                                         \
    const T* m = mask;                                                                          \
    T*       y = output;                                                                        \
    T        values[DATAMUNGE_NN_DROPOUT_SCALAR + 4];                                           \
    for (size_t i = 0; i < 4; ++i)                                                              \
      values[DATAMUNGE_NN_DROPOUT_SCALAR + i] = (T)plan.scalars[i];                             \
    for (size_t i = 0; i < count; ++i) {                                                        \
      values[DATAMUNGE_NN_DROPOUT_INPUT] = x[i];                                                \
      values[DATAMUNGE_NN_DROPOUT_MASK]  = m[mask_index(layout, i)];                            \
      for (size_t j = 0; j < plan.size; ++j) {                                                  \
        const datamunge_nn_DropoutStep step = plan.steps[j];                                    \
        const T                        a = values[step.left], b = values[step.right];           \
        T*                             result = &values[DATAMUNGE_NN_DROPOUT_FIRST_RESULT + j]; \
        switch (step.operation) {                                                               \
          case DATAMUNGE_NN_ADD:                                                                \
            *result = a + b;                                                                    \
            break;                                                                              \
          case DATAMUNGE_NN_SUBTRACT:                                                           \
            *result = a - b;                                                                    \
            break;                                                                              \
          case DATAMUNGE_NN_DIVIDE:                                                             \
            *result = a / b;                                                                    \
            break;                                                                              \
          default:                                                                              \
            *result = a * b;                                                                    \
            break;                                                                              \
        }                                                                                       \
      }                                                                                         \
      y[i] = values[DATAMUNGE_NN_DROPOUT_FIRST_RESULT + plan.size - 1];                         \
    }                                                                                           \
  } while (0)

datamunge_status datamunge_nn_dropout_forward(
    datamunge_nn_DropoutVariant variant,
    datamunge_nn_Generator*     generator,
    double                      rate,
    bool                        training,
    const void*                 input,
    int                         dtype,
    const int64_t*              shape,
    size_t                      rank,
    void*                       output) {
  if (rank > INT64_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "dropout: invalid input rank");
  datamunge_nn_DropoutPlan plan;
  DATAMUNGE_TRY(datamunge_nn_dropout_plan(variant, rate, training, (int64_t)rank, &plan));
  if (dtype != DATAMUNGE_NN_FLOAT32 && dtype != DATAMUNGE_NN_FLOAT64)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dropout: expected Float32 or Float64");
  const size_t width    = datamunge_nn_dtype_size(dtype);
  int64_t      elements = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel(shape, rank, &elements));
  if ((uint64_t)elements > SIZE_MAX / width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "dropout: input extent overflows size_t");
  const size_t count = (size_t)elements;
  if (count && (!input || !output))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dropout: missing input or output buffer");
  if (!plan.active) {
    if (count && input != output)
      memmove(output, input, count * width);
    return DATAMUNGE_OK;
  }

  MaskLayout layout;
  DATAMUNGE_TRY(mask_layout(&plan, shape, rank, count, &layout));
  if (layout.samples > SIZE_MAX / width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "dropout: mask extent overflows size_t");
  void* mask = layout.samples ? datamunge_alloc(layout.samples * width) : NULL;
  if (layout.samples && !mask)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "dropout: allocating the mask");
  const datamunge_status status = datamunge_nn_random_fill(
      generator, dtype, plan.distribution, plan.first, plan.second, mask, layout.samples);
  if (status == DATAMUNGE_OK) {
    if (dtype == DATAMUNGE_NN_FLOAT32)
      APPLY_STEPS(float);
    else
      APPLY_STEPS(double);
  }
  datamunge_free(mask);
  return status;
}
