/** @file elementwise_test.c
 *  @brief Packed and broadcast elementwise operations on native tensor storage. */
#include <datamunge/nn/elementwise.h>
#include "../check.h"
#include <float.h>
#include <stdlib.h>

int main(void) {
  const int32_t ints[] = {1, -3, INT32_MAX, INT32_MIN};
  int32_t result[8];
  const int32_t one = 1;
  CHECK_OK(datamunge_nn_binary_packed(ints, &one, result, 4, DATAMUNGE_NN_INT32,
                                    false, true, DATAMUNGE_NN_ADD));
  CHECK(result[0] == 2 && result[1] == -2 && result[2] == INT32_MIN && result[3] == INT32_MIN + 1);
  CHECK_OK(datamunge_nn_binary_packed(ints, &one, result, 4, DATAMUNGE_NN_INT32,
                                    false, true, DATAMUNGE_NN_ELEMENT_MAX));
  CHECK(result[0] == 1 && result[1] == 1 && result[2] == INT32_MAX && result[3] == 1);
  CHECK_STATUS(datamunge_nn_binary_packed(ints, &one, result, 4, DATAMUNGE_NN_INT32,
                                        false, true, DATAMUNGE_NN_DIVIDE), DATAMUNGE_INVALID_ARGUMENT);

  const float left[] = {1, 2, 3, 4, 5, 6};
  const float right[] = {0.5f, 2, 3};
  float out[6];
  const datamunge_nn_TensorLayout a = {(int64_t[]){2, 3}, (int64_t[]){3, -1}, 2, 2,
                                      sizeof left, DATAMUNGE_NN_FLOAT32};
  const datamunge_nn_TensorLayout b = {(int64_t[]){3}, NULL, 1, 0,
                                      sizeof right, DATAMUNGE_NN_FLOAT32};
  CHECK_OK(datamunge_nn_binary_view(left, a, right, b, out, sizeof out, (int64_t[]){2, 3}, 2,
                                  DATAMUNGE_NN_MULTIPLY));
  CHECK(memcmp(out, (float[]){1.5f, 4, 3, 3, 10, 12}, sizeof out) == 0);
  CHECK_OK(datamunge_nn_binary_view(left, a, right, b, out, sizeof out, (int64_t[]){2, 3}, 2,
                                  DATAMUNGE_NN_POWER));
  CHECK_NEAR(out[0], sqrtf(3), 1e-6f);
  CHECK(out[1] == 4 && out[2] == 1 && out[4] == 25 && out[5] == 64);
  CHECK_STATUS(datamunge_nn_binary_view(left, a, right, b, out, sizeof out, (int64_t[]){3, 2}, 2,
                                      DATAMUNGE_NN_ADD), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_binary_view(left, a, right, b, out, sizeof out - 1, (int64_t[]){2, 3}, 2,
                                      DATAMUNGE_NN_ADD), DATAMUNGE_INVALID_ARGUMENT);

  const double x[] = {NAN, 0.0, DBL_MAX}, y[] = {1.0, -0.0, 0.5};
  double d[3];
  CHECK_OK(datamunge_nn_binary_packed(x, y, d, 3, DATAMUNGE_NN_FLOAT64, false, false, DATAMUNGE_NN_ELEMENT_MIN));
  CHECK(d[0] == 1 && !signbit(d[1]) && d[2] == 0.5);
  /* Ordered extrema keep the left operand's signed zero in either order. */
  const double zeros_a[] = {0.0, -0.0}, zeros_b[] = {-0.0, 0.0};
  const float zeros_fa[] = {0.0f, -0.0f}, zeros_fb[] = {-0.0f, 0.0f};
  float zeros_fout[2];
  const datamunge_nn_BinaryOp extrema[] = {DATAMUNGE_NN_ELEMENT_MIN, DATAMUNGE_NN_ELEMENT_MAX};
  for (size_t i = 0; i < 2; ++i) {
    CHECK_OK(datamunge_nn_binary_packed(zeros_a, zeros_b, d, 2, DATAMUNGE_NN_FLOAT64,
                                      false, false, extrema[i]));
    CHECK(!signbit(d[0]) && signbit(d[1]));
    CHECK_OK(datamunge_nn_binary_packed(zeros_fa, zeros_fb, zeros_fout, 2, DATAMUNGE_NN_FLOAT32,
                                      false, false, extrema[i]));
    CHECK(!signbit(zeros_fout[0]) && signbit(zeros_fout[1]));
  }
  CHECK_OK(datamunge_nn_binary_packed(x, y, d, 3, DATAMUNGE_NN_FLOAT64, false, false, DATAMUNGE_NN_MUL_ADD_SELF));
  CHECK(d[2] == DBL_MAX);
  CHECK_OK(datamunge_nn_binary_packed(y, x, d, 3, DATAMUNGE_NN_FLOAT64, false, false, DATAMUNGE_NN_MUL_BY_DOUBLED));
  CHECK(isinf(d[2]));

  CHECK_OK(datamunge_nn_unary_view(left, a, out, sizeof out, DATAMUNGE_NN_SQUARE));
  CHECK(memcmp(out, (float[]){9, 4, 1, 36, 25, 16}, sizeof out) == 0);
  CHECK_OK(datamunge_nn_unary_packed(ints, result, 4, DATAMUNGE_NN_INT32, DATAMUNGE_NN_ABSOLUTE));
  CHECK(result[0] == 1 && result[1] == 3 && result[2] == INT32_MAX && result[3] == INT32_MIN);
  CHECK_OK(datamunge_nn_unary_packed(y, d, 3, DATAMUNGE_NN_FLOAT64, DATAMUNGE_NN_RELU6));
  CHECK(d[0] == 1 && signbit(d[1]) && d[2] == 0.5);
  CHECK_OK(datamunge_nn_unary_packed(x, d, 3, DATAMUNGE_NN_FLOAT64, DATAMUNGE_NN_SIGN));
  CHECK(d[0] == 0 && d[1] == 0 && d[2] == 1);
  CHECK_OK(datamunge_nn_unary_packed(y, d, 3, DATAMUNGE_NN_FLOAT64, DATAMUNGE_NN_ROUND));
  CHECK(d[0] == 1 && signbit(d[1]) && d[2] == 0);

  uint8_t flags[6];
  CHECK_OK(datamunge_nn_binary_packed(x, y, flags, 3, DATAMUNGE_NN_FLOAT64, false, false, DATAMUNGE_NN_EQUAL));
  CHECK(memcmp(flags, (uint8_t[]){0, 1, 0}, 3) == 0);
  CHECK_OK(datamunge_nn_binary_view(left, a, right, b, flags, sizeof flags, (int64_t[]){2, 3}, 2,
                                  DATAMUNGE_NN_GREATER));
  CHECK(memcmp(flags, (uint8_t[]){1, 0, 0, 1, 1, 1}, sizeof flags) == 0);
  CHECK_OK(datamunge_nn_unary_packed(x, flags, 3, DATAMUNGE_NN_FLOAT64, DATAMUNGE_NN_IS_NAN));
  CHECK(memcmp(flags, (uint8_t[]){1, 0, 0}, 3) == 0);
  CHECK_OK(datamunge_nn_unary_packed(x, flags, 3, DATAMUNGE_NN_FLOAT64, DATAMUNGE_NN_IS_FINITE));
  CHECK(memcmp(flags, (uint8_t[]){0, 1, 1}, 3) == 0);
  CHECK_OK(datamunge_nn_unary_view(left, a, out, sizeof out, DATAMUNGE_NN_LOG));
  CHECK_NEAR(out[0], logf(3), 1e-6f);
  CHECK_NEAR(out[3], logf(6), 1e-6f);
  const double softplus_input[] = {copysign(NAN, 1.0), copysign(NAN, -1.0), -0.0};
  CHECK_OK(datamunge_nn_unary_packed(softplus_input, d, 3, DATAMUNGE_NN_FLOAT64, DATAMUNGE_NN_SOFTPLUS));
  CHECK(isnan(d[0]) && !signbit(d[0]) && isnan(d[1]) && signbit(d[1]) && d[2] == log(2.0));

  const uint8_t condition[] = {0, 0, 1};
  const uint32_t lhs[] = {UINT32_C(0x7fc00abc), 0, 0, UINT32_C(0x80000000), 0, 0};
  const uint32_t rhs[] = {0, UINT32_C(0x40400000), UINT32_C(0x7fc00def)};
  uint32_t selected[6];
  const datamunge_nn_TensorLayout mask = {(int64_t[]){3}, (int64_t[]){-1}, 1, 2,
                                         sizeof condition, DATAMUNGE_NN_BOOL};
  const datamunge_nn_TensorLayout lhs_view = {(int64_t[]){2, 3}, NULL, 2, 0,
                                             sizeof lhs, DATAMUNGE_NN_FLOAT32};
  CHECK_OK(datamunge_nn_where_view(condition, mask, lhs, lhs_view, rhs, b, selected,
                                   sizeof selected, (int64_t[]){2, 3}, 2));
  CHECK(memcmp(selected, (uint32_t[]){lhs[0], rhs[1], rhs[2], lhs[3], rhs[1], rhs[2]}, sizeof selected) == 0);
  CHECK_STATUS(datamunge_nn_where_view(condition, mask, selected, lhs_view, rhs, b, selected,
                                       sizeof selected, (int64_t[]){2, 3}, 2), DATAMUNGE_INVALID_ARGUMENT);

  const float activation_input[] = {-2.0f, 3.0f};
  CHECK_OK(datamunge_nn_activation_packed(activation_input, NULL, out, 2, DATAMUNGE_NN_FLOAT32,
                                        DATAMUNGE_NN_LEAKY_RELU, 0.25, 0.0));
  CHECK(out[0] == -0.5f && out[1] == 3.0f);
  CHECK_OK(datamunge_nn_activation_view(left, a, NULL, (datamunge_nn_TensorLayout){0}, out,
                                       sizeof out, DATAMUNGE_NN_POWER_SCALAR, 2.0, 0.0));
  CHECK(memcmp(out, (float[]){9, 4, 1, 36, 25, 16}, sizeof out) == 0);
  CHECK_OK(datamunge_nn_activation_packed(ints, NULL, result, 4, DATAMUNGE_NN_INT32,
                                         DATAMUNGE_NN_CLIP, -2.9, 2.1));
  CHECK(memcmp(result, (int32_t[]){1, -2, 2, -2}, 4 * sizeof *result) == 0);
  CHECK_STATUS(datamunge_nn_activation_packed(ints, NULL, result, 4, DATAMUNGE_NN_INT32,
                                             DATAMUNGE_NN_CLIP, 2, -2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_nn_activation_packed(x, y, d, 3, DATAMUNGE_NN_FLOAT64,
                                         DATAMUNGE_NN_LEAKY_RELU_GRAD, 0.5, 0));
  CHECK(d[0] == 0.5 && signbit(d[1]) && d[2] == 0.5);
  const float masks[] = {-2, 0, 3, 1, -1, -3};
  CHECK_OK(datamunge_nn_activation_view(masks, a, right, b, out, sizeof out,
                                       DATAMUNGE_NN_LEAKY_RELU_GRAD, 0.5, 0));
  CHECK(memcmp(out, (float[]){0.5f, 1, 1.5f, 0.25f, 1, 3}, sizeof out) == 0);
  CHECK_OK(datamunge_nn_activation_packed(activation_input, NULL, out, 2, DATAMUNGE_NN_FLOAT32,
                                         DATAMUNGE_NN_ELU, 0.75, 0));
  CHECK_NEAR(out[0], 0.75 * expm1(-2.0), 1e-6);
  CHECK(out[1] == 3);
  CHECK_OK(datamunge_nn_activation_packed(activation_input, NULL, out, 2, DATAMUNGE_NN_FLOAT32,
                                         DATAMUNGE_NN_SELU, 0, 0));
  CHECK_NEAR(out[0], 1.050700987 * (1.673263242 * expm1(-2.0)), 1e-6);
  CHECK_NEAR(out[1], 3 * 1.050700987, 1e-6);
  CHECK_OK(datamunge_nn_activation_packed(activation_input, NULL, out, 2, DATAMUNGE_NN_FLOAT32,
                                         DATAMUNGE_NN_GELU_ERF, 0, 0));
  CHECK_NEAR(out[0], -0.0455003, 1e-6);
  CHECK_NEAR(out[1], 2.9959503, 1e-6);

  const float bias_input[] = {1, -2, 3, -4}, bias[] = {-2, 3};
  const float seed[] = {3, 4, 1000, 5, 6};
  float input_grad[4], bias_grad[2];
  CHECK_OK(datamunge_nn_bias_relu_forward(bias_input, bias, out, 2, 2, DATAMUNGE_NN_FLOAT32));
  CHECK(memcmp(out, (float[]){0, 1, 1, 0}, 4 * sizeof *out) == 0);
  CHECK_OK(datamunge_nn_bias_relu_backward(out, seed, 3, input_grad, bias_grad, 2, 2, DATAMUNGE_NN_FLOAT32));
  CHECK(memcmp(input_grad, (float[]){0, 4, 5, 0}, sizeof input_grad) == 0);
  CHECK(bias_grad[0] == 5 && bias_grad[1] == 4);
  CHECK_STATUS(datamunge_nn_bias_relu_backward(out, seed, 1, input_grad, bias_grad, 2, 2, DATAMUNGE_NN_FLOAT32),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_nn_bias_relu_backward(NULL, NULL, 2, NULL, bias_grad, 0, 2, DATAMUNGE_NN_FLOAT32));
  CHECK(bias_grad[0] == 0 && bias_grad[1] == 0);
  CHECK_STATUS(datamunge_nn_bias_relu_forward(bias_input, bias, out, INT64_MAX, 2, DATAMUNGE_NN_FLOAT32),
               DATAMUNGE_OVERFLOW);

  const size_t n = 129, m = 263, count = n * m;
  float* inputs = malloc(count * sizeof *inputs);
  float* output = malloc(count * sizeof *output);
  CHECK(inputs != NULL && output != NULL);
  if (inputs && output) {
    for (size_t i = 0; i < count; ++i) inputs[i] = (float)(i % 31);
    const int64_t shape[] = {(int64_t)n, (int64_t)m}, strides[] = {1, (int64_t)n};
    const datamunge_nn_TensorLayout view = {shape, strides, 2, 0, count * sizeof(float), DATAMUNGE_NN_FLOAT32};
    CHECK_OK(datamunge_nn_binary_view(inputs, view, inputs, view, output, count * sizeof(float), shape, 2,
                                    DATAMUNGE_NN_ADD));
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < m; ++j) CHECK(output[i*m+j] == 2 * inputs[j*n+i]);
    CHECK_STATUS(datamunge_nn_binary_view(inputs, view, inputs, view, inputs, count * sizeof(float), shape, 2,
                                        DATAMUNGE_NN_ADD), DATAMUNGE_INVALID_ARGUMENT);
  }
  free(inputs);
  free(output);
  return check_finish();
}
