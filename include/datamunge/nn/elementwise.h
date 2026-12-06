/** @file elementwise.h
 *  @brief CPU elementwise operations over packed or broadcast tensor layouts. */
#ifndef DATAMUNGE_NN_ELEMENTWISE_H
#define DATAMUNGE_NN_ELEMENTWISE_H

#include <datamunge/nn/tensor.h>

DATAMUNGE_C_BEGIN

/** @brief Binary operations on operands already converted to a common dtype.
 *  Signed integer arithmetic retains the low bits in the result dtype. Floating
 *  extrema select the left operand on ties and the right operand on unordered comparisons. */
typedef enum datamunge_nn_BinaryOp {
  DATAMUNGE_NN_ADD,
  DATAMUNGE_NN_SUBTRACT,
  DATAMUNGE_NN_MULTIPLY,
  DATAMUNGE_NN_DIVIDE,         /**< Float32 and Float64 only. */
  DATAMUNGE_NN_POWER,          /**< Float32 and Float64 only. */
  DATAMUNGE_NN_ELEMENT_MAX,
  DATAMUNGE_NN_ELEMENT_MIN,
  DATAMUNGE_NN_SQUARED_DIFFERENCE,
  DATAMUNGE_NN_ATAN2,          /**< Float32 and Float64 only. */
  DATAMUNGE_NN_MUL_ADD_SELF,   /**< Compute a * b, then add that product to itself. */
  DATAMUNGE_NN_MUL_BY_DOUBLED, /**< Compute b + b before multiplying by a. */
  DATAMUNGE_NN_EQUAL,
  DATAMUNGE_NN_NOT_EQUAL,
  DATAMUNGE_NN_LESS,
  DATAMUNGE_NN_LESS_EQUAL,
  DATAMUNGE_NN_GREATER,
  DATAMUNGE_NN_GREATER_EQUAL,
  DATAMUNGE_NN_LOGICAL_AND, /**< Boolean inputs only. */
  DATAMUNGE_NN_LOGICAL_OR   /**< Boolean inputs only. */
} datamunge_nn_BinaryOp;

/** @brief Unary operations. Predicates produce Bool output.
 *  Negate and square require numeric inputs. The operations from sqrt through
 *  softsign, as well as the finiteness and NaN predicates, require Float32 or Float64. */
typedef enum datamunge_nn_UnaryOp {
  DATAMUNGE_NN_NEGATE,
  DATAMUNGE_NN_SQUARE,
  DATAMUNGE_NN_ABSOLUTE,
  DATAMUNGE_NN_SIGN,
  DATAMUNGE_NN_FLOOR,
  DATAMUNGE_NN_CEIL,
  DATAMUNGE_NN_ROUND, /**< Round according to the current floating-point mode. */
  DATAMUNGE_NN_RELU,
  DATAMUNGE_NN_RELU6,
  DATAMUNGE_NN_SQRT,
  DATAMUNGE_NN_RSQRT,
  DATAMUNGE_NN_RECIPROCAL,
  DATAMUNGE_NN_EXP,
  DATAMUNGE_NN_LOG,
  DATAMUNGE_NN_LOG1P,
  DATAMUNGE_NN_EXPM1,
  DATAMUNGE_NN_SIN,
  DATAMUNGE_NN_COS,
  DATAMUNGE_NN_TAN,
  DATAMUNGE_NN_ASIN,
  DATAMUNGE_NN_ACOS,
  DATAMUNGE_NN_ATAN,
  DATAMUNGE_NN_SINH,
  DATAMUNGE_NN_COSH,
  DATAMUNGE_NN_ERF,
  DATAMUNGE_NN_ERFC,
  DATAMUNGE_NN_LGAMMA,
  DATAMUNGE_NN_DIGAMMA,
  DATAMUNGE_NN_TRIGAMMA,
  DATAMUNGE_NN_SIGMOID,
  DATAMUNGE_NN_TANH,
  DATAMUNGE_NN_SOFTPLUS,
  DATAMUNGE_NN_SOFTSIGN,
  DATAMUNGE_NN_LOGICAL_NOT, /**< Boolean input only. */
  DATAMUNGE_NN_IS_FINITE,
  DATAMUNGE_NN_IS_NAN
} datamunge_nn_UnaryOp;

/** @brief Apply a unary operation to a contiguous host array.
 *  @param input Aligned input of count elements.
 *  @param output Aligned packed destination, disjoint from input.
 *  @param count Number of elements.
 *  @param dtype Input representation. Predicates write Bool, other operations preserve dtype.
 *  @param operation Unary operation.
 *  @return DATAMUNGE_OK or an argument, extent or scheduler error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_unary_packed(
    const void* input, void* output, int64_t count, int dtype, datamunge_nn_UnaryOp operation);

/** @brief Apply a unary operation to a signed-stride or broadcast host view.
 *  @param input Aligned host storage.
 *  @param layout Input shape, dtype and strides. A null stride array means packed.
 *  @param output Aligned packed destination, disjoint from input.
 *  @param output_bytes Accessible destination bytes.
 *  @param operation Unary operation.
 *  @return DATAMUNGE_OK or an argument, layout, extent, allocation or scheduler error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_unary_view(
    const void* input, datamunge_nn_TensorLayout layout, void* output, size_t output_bytes,
    datamunge_nn_UnaryOp operation);

/** @brief Apply a binary operation to a contiguous range or scalar broadcasts.
 *  @param left First aligned array of count elements, or one element if left_scalar.
 *  @param right Second aligned array of count elements, or one element if right_scalar.
 *  @param output Aligned packed destination, disjoint from both inputs.
 *  @param count Number of elements to write.
 *  @param dtype Common input dtype. Comparisons and logical operations write Bool.
 *               Arithmetic preserves the numeric dtype.
 *  @param left_scalar Whether every result reads one left element.
 *  @param right_scalar Whether every result reads one right element.
 *  @param operation Binary operation to apply.
 *  @return DATAMUNGE_OK or an argument, extent or scheduler error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_binary_packed(
    const void* left, const void* right, void* output, int64_t count, int dtype,
    bool left_scalar, bool right_scalar, datamunge_nn_BinaryOp operation);

/** @brief Apply a binary operation to views that broadcast to the specified output shape.
 *  @param left Aligned host storage for the left operand.
 *  @param left_layout Shape, dtype and signed strides of the left operand.
 *  @param right Aligned host storage for the right operand.
 *  @param right_layout Shape, dtype and signed strides of the right operand.
 *  @param output Aligned packed destination, disjoint from both operands.
 *  @param output_bytes Accessible bytes in output.
 *  @param shape Output dimensions, with which both operands broadcast.
 *  @param rank Number of output dimensions.
 *  @param operation Binary operation. Comparisons and logical operations write Bool.
 *  @return DATAMUNGE_OK or an argument, layout, extent, allocation or scheduler error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_binary_view(
    const void* left, datamunge_nn_TensorLayout left_layout,
    const void* right, datamunge_nn_TensorLayout right_layout,
    void* output, size_t output_bytes, const int64_t* shape, size_t rank, datamunge_nn_BinaryOp operation);

/** @brief Select between two host views elementwise using a Boolean condition.
 *  @param condition Borrowed Boolean storage.
 *  @param condition_layout Shape and strides of condition.
 *  @param left Borrowed storage for true entries.
 *  @param left_layout Shape, dtype and strides of left.
 *  @param right Borrowed storage for false entries.
 *  @param right_layout Shape and strides of right, with the same dtype as left.
 *  @param output Packed output disjoint from the operands.
 *  @param output_bytes Accessible bytes in output.
 *  @param shape Output dimensions, with which all operands broadcast.
 *  @param rank Number of output axes.
 *  @return DATAMUNGE_OK or a layout, extent, allocation or scheduler error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_where_view(
    const void* condition, datamunge_nn_TensorLayout condition_layout,
    const void* left, datamunge_nn_TensorLayout left_layout,
    const void* right, datamunge_nn_TensorLayout right_layout,
    void* output, size_t output_bytes, const int64_t* shape, size_t rank);

/** @brief Scalar-parameterized kernels and fused activation kernels.
 *  Clip and the leaky ReLU gradient also accept signed integers. Clip accepts
 *  Bool. Scalar parameters are converted to the input dtype for computation. */
typedef enum datamunge_nn_ActivationOp {
  DATAMUNGE_NN_POWER_SCALAR,     /**< Power with the first parameter as exponent. */
  DATAMUNGE_NN_CLIP,             /**< Clip using the first and second parameters as bounds. */
  DATAMUNGE_NN_LEAKY_RELU,       /**< Leaky ReLU with the first parameter as slope. */
  DATAMUNGE_NN_ELU,              /**< ELU with the first parameter as alpha. */
  DATAMUNGE_NN_SELU,             /**< SELU with its fixed scale and alpha. */
  DATAMUNGE_NN_GELU_ERF,         /**< GELU using the error function. */
  DATAMUNGE_NN_LEAKY_RELU_GRAD   /**< Scale the seed by the first parameter where input is nonpositive or NaN. */
} datamunge_nn_ActivationOp;

/** @brief Apply a kernel to aligned packed host arrays.
 *  @param input Array of count input elements.
 *  @param seed Array of count elements for leaky ReLU gradient, ignored otherwise.
 *  @param output Array of count elements, disjoint from the inputs.
 *  @param count Number of elements.
 *  @param dtype Common input and output dtype.
 *  @param operation Kernel to apply.
 *  @param first First scalar parameter as defined by operation.
 *  @param second Second scalar parameter as defined by operation.
 *  @return DATAMUNGE_OK or an argument, extent or scheduler error.
 *
 *  @par Example
 *  @code
 *  const float input[] = {-2.0f, 3.0f};
 *  float output[2];
 *  datamunge_nn_activation_packed(input, NULL, output, 2, DATAMUNGE_NN_FLOAT32,
 *                                 DATAMUNGE_NN_LEAKY_RELU, 0.25, 0.0);
 *  // output contains -0.5 and 3.0.
 *  @endcode
 *  @see datamunge_nn_activation_view() */
DATAMUNGE_C_API datamunge_status datamunge_nn_activation_packed(
    const void* input, const void* seed, void* output, int64_t count, int dtype,
    datamunge_nn_ActivationOp operation, double first, double second);

/** @brief Apply a kernel to signed-stride host views.
 *  @param input Aligned storage for the input tensor.
 *  @param layout Shape, dtype and signed strides of input.
 *  @param seed Aligned seed storage for leaky ReLU gradient, ignored otherwise.
 *  @param seed_layout Layout of seed, with the same dtype and broadcastable to input.
 *  @param output Packed output in the input dtype and shape, disjoint from inputs.
 *  @param output_bytes Accessible bytes in output.
 *  @param operation Kernel to apply.
 *  @param first First scalar parameter as defined by operation.
 *  @param second Second scalar parameter as defined by operation.
 *  @return DATAMUNGE_OK or an argument, layout, extent, allocation or scheduler error.
 *  @see datamunge_nn_activation_packed() for an example. */
DATAMUNGE_C_API datamunge_status datamunge_nn_activation_view(
    const void* input, datamunge_nn_TensorLayout layout, const void* seed,
    datamunge_nn_TensorLayout seed_layout, void* output, size_t output_bytes,
    datamunge_nn_ActivationOp operation, double first, double second);

/** @brief Add a bias vector to every packed matrix row and apply ReLU.
 *  @param input Aligned packed matrix with rows by cols elements.
 *  @param bias Aligned vector of cols elements.
 *  @param output Aligned packed matrix disjoint from both inputs.
 *  @param rows Number of rows.
 *  @param cols Number of columns.
 *  @param dtype Float32 or Float64 for all arrays.
 *  @return DATAMUNGE_OK or an argument, extent or scheduler error.
 *
 *  @par Example
 *  @code
 *  const float input[] = {1, -2, 3, -4}, bias[] = {-2, 3};
 *  float output[4];
 *  datamunge_nn_bias_relu_forward(input, bias, output, 2, 2, DATAMUNGE_NN_FLOAT32);
 *  // output contains 0, 1, 1, and 0.
 *  @endcode
 *  @see datamunge_nn_bias_relu_backward() */
DATAMUNGE_C_API datamunge_status datamunge_nn_bias_relu_forward(
    const void* input, const void* bias, void* output, int64_t rows, int64_t cols, int dtype);

/** @brief Apply the ReLU mask from the forward output and sum its gradients by column.
 *  Fixed chunks and double accumulation give the same sums across worker counts.
 *  A matrix with zero rows yields a zero bias gradient.
 *  @param output Aligned packed forward result with rows by cols elements.
 *  @param seed Aligned upstream matrix with unit column stride.
 *  @param seed_stride Distance between seed rows in elements, at least cols.
 *  @param input_grad Aligned packed input gradient, disjoint from the other arrays.
 *  @param bias_grad Aligned vector of cols bias gradients, disjoint from the other arrays.
 *  @param rows Number of rows.
 *  @param cols Number of columns.
 *  @param dtype Float32 or Float64 for all arrays.
 *  @return DATAMUNGE_OK or an argument, extent, allocation or scheduler error.
 *
 *  @par Example
 *  @code
 *  const float output[] = {0, 1, 1, 0}, seed[] = {3, 4, 5, 6};
 *  float input_grad[4], bias_grad[2];
 *  datamunge_nn_bias_relu_backward(output, seed, 2, input_grad, bias_grad, 2, 2, DATAMUNGE_NN_FLOAT32);
 *  // input_grad contains 0, 4, 5, and 0. bias_grad contains 5 and 4.
 *  @endcode
 *  @see datamunge_nn_bias_relu_forward() */
DATAMUNGE_C_API datamunge_status datamunge_nn_bias_relu_backward(
    const void* output, const void* seed, int64_t seed_stride, void* input_grad,
    void* bias_grad, int64_t rows, int64_t cols, int dtype);

DATAMUNGE_C_END
#endif
