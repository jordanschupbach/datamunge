/** @file attention_variants.c
 *  @brief Native attention variant formulas and local keep mask. */

#include <datamunge/nn/dtype.h>
#include <math.h>
#include <string.h>

#include "attention_variants_impl.h"

/** @brief Primary input slot. */
#define X DATAMUNGE_NN_VARIANT_X
/** @brief Second input slot. */
#define Y DATAMUNGE_NN_VARIANT_Y
/** @brief Third input slot. */
#define Z DATAMUNGE_NN_VARIANT_Z
/** @brief First scratch slot. */
#define A DATAMUNGE_NN_VARIANT_A
/** @brief Second scratch slot. */
#define B DATAMUNGE_NN_VARIANT_B
/** @brief Third scratch slot. */
#define C DATAMUNGE_NN_VARIANT_C
/** @brief Result slot. */
#define OUT DATAMUNGE_NN_VARIANT_OUT

/** @brief Execute a primitive and propagate its first failure. */
#define STEP(operation, destination, left, right, ...)                      \
  DATAMUNGE_TRY(backend->apply(                                             \
      backend->user,                                                        \
      &(datamunge_nn_VariantStep){.op   = DATAMUNGE_NN_VARIANT_##operation, \
                                  .dest = destination,                      \
                                  .lhs  = left,                             \
                                  .rhs  = right,                            \
                                  __VA_ARGS__}))
/** @brief Second scratch slot. */
/** @brief Execute a binary primitive without additional arguments. */
#define BINARY(op, dest, lhs, rhs) STEP(op, dest, lhs, rhs, .number = 0)
/** @brief Execute a unary primitive with the supplied optional fields. */
#define UNARY(op, dest, lhs, ...) STEP(op, dest, lhs, lhs, __VA_ARGS__)

/** @brief Validate the primitive adapter before executing any steps. */
static datamunge_status check_backend(const datamunge_nn_VariantBackend* backend) {
  if (!backend || !backend->apply)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "attention variants: incomplete backend");
  return DATAMUNGE_OK;
}

/** @brief Check one operand without looking at later operands on failure. */
static datamunge_status
check_rank(datamunge_nn_ShapeSpan shape, size_t minimum, size_t maximum, const char* diagnostic) {
  if (shape.rank == SIZE_MAX)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Tensor: use of an undefined tensor");
  if (shape.rank < minimum || shape.rank > maximum || !shape.dims)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", diagnostic);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_kernel_attention(
    const datamunge_nn_VariantBackend* backend,
    datamunge_nn_ShapeSpan             q,
    datamunge_nn_ShapeSpan             k,
    datamunge_nn_ShapeSpan             v,
    bool                               causal,
    double                             eps) {
  DATAMUNGE_TRY(check_backend(backend));
  const char* rank_error = "kernel_attention: inputs need at least two axes";
  DATAMUNGE_TRY(check_rank(q, 2, SIZE_MAX, rank_error));
  DATAMUNGE_TRY(check_rank(k, 2, SIZE_MAX, rank_error));
  DATAMUNGE_TRY(check_rank(v, 2, SIZE_MAX, rank_error));
  if (q.dims[q.rank - 1] != k.dims[k.rank - 1])
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "kernel_attention: query and key features differ in length");
  const int64_t queries = q.dims[q.rank - 2], keys = k.dims[k.rank - 2];
  if (keys != v.dims[v.rank - 2])
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "kernel_attention: keys and values differ in length");
  if (queries < 0 || keys < 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "kernel_attention: negative sequence dimension");

  if (causal) {
    if (queries > keys)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kernel_attention: causal needs Tq <= Tk");

    // Accumulate key/value outer products and keys, then align them with the query suffix.
    UNARY(EXPAND, A, Y, .axis = -1);
    UNARY(EXPAND, B, Z, .axis = -2);
    BINARY(MUL, A, A, B);
    UNARY(CUMSUM, A, A, .axis = -3);
    UNARY(NARROW, A, A, .axis = -3, .start = keys - queries, .count = queries);
    UNARY(CUMSUM, B, Y, .axis = -2);
    UNARY(NARROW, B, B, .axis = -2, .start = keys - queries, .count = queries);
    UNARY(EXPAND, C, X, .axis = -2);
    BINARY(MATMUL, OUT, C, A);
    UNARY(SQUEEZE, OUT, OUT, .axis = -2);
    BINARY(MUL, B, X, B);
    UNARY(SUM_KEEP, B, B, .axis = -1);
    UNARY(ADD_SCALAR, B, B, .number = eps);
  } else {
    UNARY(SWAP, A, Y, .axis = -2, .start = -1);
    BINARY(MATMUL, A, A, Z);
    UNARY(SUM_KEEP, B, Y, .axis = -2);
    BINARY(MUL, B, X, B);
    UNARY(SUM_KEEP, B, B, .axis = -1);
    UNARY(ADD_SCALAR, B, B, .number = eps);
    BINARY(MATMUL, OUT, X, A);
  }
  BINARY(DIV, OUT, OUT, B);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_elu_feature_map(const datamunge_nn_VariantBackend* backend) {
  DATAMUNGE_TRY(check_backend(backend));
  UNARY(ELU, OUT, X, .number = 0);
  UNARY(ADD_SCALAR, OUT, OUT, .number = 1.0);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_positive_random_features(
    const datamunge_nn_VariantBackend* backend,
    datamunge_nn_ShapeSpan             input,
    datamunge_nn_ShapeSpan             projection,
    double                             scale) {
  DATAMUNGE_TRY(check_backend(backend));
  const char* shape_error = "positive_random_features: w must be [m, d] with d = x.size(-1)";
  DATAMUNGE_TRY(check_rank(projection, 2, 2, shape_error));
  DATAMUNGE_TRY(check_rank(input, 1, SIZE_MAX, shape_error));
  const int64_t width = input.dims[input.rank - 1];
  if (width != projection.dims[1])
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", shape_error);

  const double input_scale = scale > 0 ? scale : 1.0 / sqrt((double)width);
  UNARY(SCALE, A, X, .number = sqrt(input_scale));
  UNARY(SWAP, B, Y, .axis = 0, .start = 1);
  BINARY(MATMUL, OUT, A, B);
  UNARY(SQUARE, B, A, .number = 0);
  UNARY(SUM_KEEP, B, B, .axis = -1);
  UNARY(SCALE, B, B, .number = 0.5);
  BINARY(SUB, OUT, OUT, B);
  UNARY(EXP, OUT, OUT, .number = 0);
  UNARY(SCALE, OUT, OUT, .number = 1.0 / sqrt((double)projection.dims[0]));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_orthogonal_gaussian_projection(
    const datamunge_nn_VariantBackend* backend,
    int64_t                            rows,
    int64_t                            width) {
  DATAMUNGE_TRY(check_backend(backend));
  if (rows < 1 || width < 1)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "orthogonal_gaussian_projection: m and d must be positive");
  for (int64_t remaining = rows; remaining > 0; remaining -= width) {
    UNARY(ORTHOGONAL, A, A, .count = width);
    UNARY(NORMAL, B, B, .count = width);
    UNARY(SQUARE, B, B, .number = 0);
    UNARY(SUM_KEEP, B, B, .axis = -1);
    UNARY(SQRT, B, B, .number = 0);
    BINARY(MUL, A, A, B);
    if (rows > width)
      UNARY(SAVE_BLOCK, A, A, .number = 0);
  }
  if (rows > width)
    UNARY(JOIN_BLOCKS, A, A, .number = 0);
  UNARY(NARROW, OUT, A, .axis = 0, .start = 0, .count = rows);
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_nn_local_mask_parameters(int64_t queries, int64_t keys, int64_t window, int64_t* width) {
  if (window < 1)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "local_keep_mask: window must be at least 1");
  if (queries < 0 || keys < 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "local_keep_mask: sizes must be non-negative");
  uint8_t pattern[8];
  if (datamunge_nn_dtype_scalar_pattern(DATAMUNGE_NN_INT64, (double)window, true, pattern) !=
      DATAMUNGE_OK)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "full: scalar outside integral dtype range");
  memcpy(width, pattern, sizeof *width);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_local_keep_mask(
    int64_t queries,
    int64_t keys,
    int64_t window,
    bool    causal,
    bool*   output) {
  int64_t width;
  DATAMUNGE_TRY(datamunge_nn_local_mask_parameters(queries, keys, window, &width));
  const int64_t dims[] = {queries, keys};
  int64_t       elements;
  DATAMUNGE_TRY(datamunge_nn_shape_numel(dims, 2, &elements));
  if (elements == 0)
    return DATAMUNGE_OK;
  if (!output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "local_keep_mask: missing output buffer");
  if ((uint64_t)elements > SIZE_MAX / sizeof *output)
    return datamunge_error(DATAMUNGE_OVERFLOW, "local_keep_mask: output size overflow");
  const int64_t minimum = causal ? 0 : 1 - width;
  for (int64_t i = 0; i < queries; ++i) {
    const int64_t aligned = keys - (queries - i);
    for (int64_t j = 0; j < keys; ++j) {
      const int64_t distance = aligned - j;
      *output++              = distance >= minimum && distance < width;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_attention_entropy(const datamunge_nn_VariantBackend* backend) {
  DATAMUNGE_TRY(check_backend(backend));
  UNARY(GREATER, A, X, .number = 0.0);
  STEP(WHERE, A, A, X, .number = 1.0);
  UNARY(LOG, A, A, .number = 0);
  BINARY(MUL, A, X, A);
  UNARY(SUM, A, A, .axis = -1);
  UNARY(NEG, OUT, A, .number = 0);
  return DATAMUNGE_OK;
}
