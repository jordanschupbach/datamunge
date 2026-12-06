#include "../../../src/datamunge/nn/device_ops.h"

#include <stdlib.h>

#include "../check.h"

/** @brief Check a packed output on the host after a CUDA launch. */
static void expect_values(
    datamunge_compute_Context* context,
    datamunge_compute_Buffer   buffer,
    const float*               expected,
    size_t                     count) {
  float actual[16] = {0};
  CHECK(count <= sizeof(actual) / sizeof(actual[0]));
  CHECK_OK(datamunge_compute_download(context, actual, buffer, count * sizeof(float)));
  for (size_t i = 0; i < count; ++i)
    CHECK_NEAR(actual[i], expected[i], 1e-6);
}

int main(void) {
  const int64_t                   shape[] = {2, 3, 4}, before[] = {1, 0, 2}, after[] = {0, 3, 1};
  int64_t                         padded[3] = {0};
  datamunge_nn_DeviceConcatLayout concat    = {0};
  CHECK_OK(datamunge_nn_device_concat_layout(shape, 3, 1, &concat));
  CHECK(concat.outer == 2 && concat.inner == 4 && concat.out_row == 12);
  CHECK_OK(datamunge_nn_device_pad_shape(shape, 3, before, after, padded));
  CHECK(padded[0] == 3 && padded[1] == 6 && padded[2] == 7);
  CHECK_STATUS(
      datamunge_nn_device_pad_shape((int64_t[]){INT64_MAX}, 1, before, after, padded),
      DATAMUNGE_LENGTH_ERROR);

  uint32_t               count    = 0;
  const datamunge_status detected = datamunge_compute_device_count(DATAMUNGE_COMPUTE_CUDA, &count);
  if (detected != DATAMUNGE_OK || !count) {
    fprintf(
        stderr,
        "CUDA unavailable: %s\n",
        detected == DATAMUNGE_OK ? "no visible devices" : datamunge_last_error());
    return getenv("DATAMUNGE_REQUIRE_CUDA") || check_failures ? 1 : 77;
  }

  datamunge_compute_Context*  context = NULL;
  datamunge_nn_DeviceKernels* kernels = NULL;
  datamunge_compute_Buffer    input = {0}, weight = {0}, out = {0}, two = {0}, four = {0};
  const size_t                f     = sizeof(float);
  const int                   dtype = DATAMUNGE_NN_FLOAT32;
  CHECK_OK(datamunge_compute_Context_create(
      (datamunge_compute_Device){DATAMUNGE_COMPUTE_CUDA, 0}, 1, &context));
  CHECK_OK(datamunge_nn_DeviceKernels_create(context, &kernels));
  CHECK_OK(datamunge_compute_allocate(context, 4 * f, &input));
  CHECK_OK(datamunge_compute_allocate(context, 4 * f, &weight));
  CHECK_OK(datamunge_compute_allocate(context, 16 * f, &out));
  CHECK_OK(datamunge_compute_Buffer_slice(out, 2 * f, 2 * f, &two));
  CHECK_OK(datamunge_compute_Buffer_slice(out, 2 * f, 4 * f, &four));
  CHECK_OK(datamunge_compute_upload(context, input, (float[]){1, -2, 3, 4}, 4 * f));
  CHECK_OK(datamunge_compute_upload(context, weight, (float[]){2, -1, 1, 3}, 4 * f));
  datamunge_compute_Buffer tail = {0};
  CHECK_OK(datamunge_compute_Buffer_slice(weight, f, 2 * f, &tail));
  CHECK_OK(datamunge_nn_device_add(kernels, dtype, four, input, tail));
  expect_values(context, four, (float[]){0, -1, 2, 5}, 4);
  CHECK_OK(datamunge_nn_device_relu(kernels, dtype, four, input));
  expect_values(context, four, (float[]){1, 0, 3, 4}, 4);
  CHECK_STATUS(datamunge_nn_device_relu(kernels, dtype, four, tail), DATAMUNGE_OUT_OF_RANGE);
  CHECK_OK(datamunge_nn_device_global_average(kernels, dtype, two, input, 1, 2, 2));
  expect_values(context, two, (float[]){2, 1}, 2);

  CHECK_OK(
      datamunge_nn_device_batch_norm(kernels, dtype, four, input, tail, tail, tail, tail, 2, 2));
  expect_values(context, four, (float[]){-3, 1 - 3 / sqrtf(3), -5, 1 + 3 / sqrtf(3)}, 4);

  const datamunge_nn_DeviceConvGeometry pointwise = {
      1, 1, 2, 2, 1, 1, 2, 1, 2, 1, 1, 1, 1, 0, 0, 1};
  CHECK(datamunge_nn_device_conv_pointwise(pointwise));
  CHECK_OK(datamunge_nn_device_conv2d(context, NULL, dtype, four, input, weight, pointwise));
  expect_values(context, four, (float[]){0, -7, 10, 9}, 4);
  const datamunge_nn_DeviceConvGeometry patches = {1, 1, 2, 1, 1, 2, 1, 1, 2, 1, 1, 1, 1, 0, 1, 1};
  CHECK_OK(datamunge_nn_device_conv2d(context, kernels, dtype, two, input, tail, patches));
  expect_values(context, two, (float[]){1, -3}, 2);
  const datamunge_nn_DevicePoolGeometry pooling = {1, 1, 2, 2, 1, 2, 1, 1, 1, 1, 0, 0};
  CHECK_OK(datamunge_nn_device_max_pool(kernels, dtype, two, input, pooling));
  expect_values(context, two, (float[]){3, 4}, 2);

  CHECK_OK(datamunge_nn_device_concat_copy(
      kernels, dtype, four, tail, (datamunge_nn_DeviceConcatLayout){2, 1, 2}, 1, 0));
  CHECK_OK(datamunge_nn_device_concat_copy(
      kernels, dtype, four, tail, (datamunge_nn_DeviceConcatLayout){2, 1, 2}, 1, 1));
  expect_values(context, four, (float[]){-1, -1, 1, 1}, 4);
  CHECK_OK(datamunge_nn_device_pad_constant(
      kernels, dtype, out, input, (int64_t[]){2, 2}, (int64_t[]){3, 3}, (int64_t[]){1, 0}, 2, -10));
  expect_values(context, out, (float[]){-10, -10, -10, 1, -2, -10, 3, 4, -10}, 9);

  datamunge_compute_Buffer_release(&out);
  datamunge_compute_Buffer_release(&weight);
  datamunge_compute_Buffer_release(&input);
  datamunge_nn_DeviceKernels_free(kernels);
  CHECK(datamunge_compute_Context_live_bytes(context) == 0);
  datamunge_compute_Context_release(context);
  return check_finish();
}
