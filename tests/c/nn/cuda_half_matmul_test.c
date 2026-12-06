#include <datamunge/nn/cuda_half_matmul.h>
#include <stdlib.h>

#include "../check.h"

/** @brief Check exact products, transposition, binary16 rounding and view validation. */
static void check_products(datamunge_nn_CudaHalfMatmul* product) {
  const float              left[]       = {1, -2, 3, 4, 0, 2};
  const float              transposed[] = {1, 4, -2, 0, 3, 2};
  const float              right[]      = {2, 1, -1, 0, 1, -2, 2, 1, -1};
  const float              expected[]   = {8, 2, 0, 12, 6, -6};
  const datamunge_cmat_f32 b            = datamunge_cmat_f32_of(right, 3, 3);
  float                    result[6]    = {0};
  const datamunge_mat_f32  out          = datamunge_mat_f32_of(result, 2, 3);
  CHECK_OK(
      datamunge_nn_CudaHalfMatmul_multiply(product, datamunge_cmat_f32_of(left, 2, 3), b, 0, out));
  for (size_t i = 0; i < 6; ++i)
    CHECK(result[i] == expected[i]);
  CHECK_OK(datamunge_nn_CudaHalfMatmul_multiply(
      product, datamunge_cmat_f32_of(transposed, 3, 2), b, 1, out));
  for (size_t i = 0; i < 6; ++i)
    CHECK(result[i] == expected[i]);

  // 1 + 2^-11 ties to 1, while the next binary16 midpoint ties up to 1 + 2^-9.
  const float near_half[] = {0x1.002p0f, 0x1.006p0f, 0x1p-24f, 0x1p-25f, 0x1p16f, -0x1p-25f};
  const float one         = 1.0f;
  CHECK_OK(datamunge_nn_CudaHalfMatmul_multiply(
      product,
      datamunge_cmat_f32_of(near_half, 6, 1),
      datamunge_cmat_f32_of(&one, 1, 1),
      0,
      datamunge_mat_f32_of(result, 6, 1)));
  CHECK(result[0] == 1.0f);
  CHECK(result[1] == 0x1.008p0f);
  CHECK(result[2] == 0x1p-24f);
  CHECK(result[3] == 0.0f);
  CHECK(isinf(result[4]) && result[4] > 0.0f);
  CHECK(result[5] == 0.0f);

  const float terms[] = {1, 0x1p-11f, 0x1p-11f, 1, 0x1p-11f, 0x1p-10f};
  CHECK_OK(datamunge_nn_CudaHalfMatmul_multiply(
      product,
      datamunge_cmat_f32_of(terms, 2, 3),
      datamunge_cmat_f32_of((float[]){1, 1, 1}, 3, 1),
      0,
      datamunge_mat_f32_of(result, 2, 1)));
  CHECK(result[0] == 0x1.004p0f); // Float32 accumulates both increments before rounding.
  CHECK(result[1] == 0x1.008p0f); // The final midpoint rounds to the even binary16 value.

  CHECK_STATUS(
      datamunge_nn_CudaHalfMatmul_multiply(
          product, (datamunge_cmat_f32){left, 2, 3, 1, 2}, b, 0, out),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_CudaHalfMatmul_multiply(
          product, datamunge_cmat_f32_of(left, 2, 3), b, 0, datamunge_mat_f32_of(result, 3, 2)),
      DATAMUNGE_INVALID_ARGUMENT);
}

int main(void) {
  size_t rows = 0, cols = 0;
  CHECK_OK(datamunge_nn_cuda_half_matmul_shape(2, 3, 2, 4, 1, &rows, &cols));
  CHECK(rows == 3 && cols == 4);
  CHECK_STATUS(
      datamunge_nn_cuda_half_matmul_shape(2, 3, 2, 4, 0, &rows, &cols), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_cuda_half_matmul_shape(0, 3, 3, 4, 0, &rows, &cols), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_cuda_half_matmul_shape(65536, 65536, 65536, 1, 0, &rows, &cols),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_cuda_half_matmul_shape(65536, 1, 1, 65536, 0, &rows, &cols),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CudaHalfMatmul: output exceeds CUDA flat indexing range");

  datamunge_compute_Context*   cpu     = NULL;
  datamunge_nn_CudaHalfMatmul* product = NULL;
  CHECK_OK(datamunge_compute_Context_create(
      (datamunge_compute_Device){DATAMUNGE_COMPUTE_CPU, 0}, 1, &cpu));
  CHECK_STATUS(datamunge_nn_CudaHalfMatmul_create(cpu, &product), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CudaHalfMatmul: a CUDA context is required");
  CHECK(product == NULL);
  datamunge_compute_Context_release(cpu);

  uint32_t               devices = 0;
  const datamunge_status detected =
      datamunge_compute_device_count(DATAMUNGE_COMPUTE_CUDA, &devices);
  if (detected != DATAMUNGE_OK || !devices) {
    fprintf(
        stderr,
        "CUDA unavailable: %s\n",
        detected == DATAMUNGE_OK ? "no visible devices" : datamunge_last_error());
    return getenv("DATAMUNGE_REQUIRE_CUDA") || check_failures ? 1 : 77;
  }

  datamunge_compute_Context* cuda = NULL;
  CHECK_OK(datamunge_compute_Context_create(
      (datamunge_compute_Device){DATAMUNGE_COMPUTE_CUDA, 0}, 1, &cuda));
  CHECK_OK(datamunge_nn_CudaHalfMatmul_create(cuda, &product));
  if (product)
    check_products(product);
  CHECK(datamunge_compute_Context_live_bytes(cuda) == 0);
  datamunge_compute_Context_release(cuda);
  if (product)
    check_products(product); // The handle keeps both compiled programs and their context alive.
  datamunge_nn_CudaHalfMatmul_free(product);
  return check_finish();
}
