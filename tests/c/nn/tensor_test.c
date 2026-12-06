/** @file tensor_test.c
 *  @brief Native tensor ownership, dense and signed layouts, and logical indexing. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/memory.h>
#include <datamunge/nn/tensor.h>
#include <stdlib.h>
#include "../check.h"

static void* test_allocate(size_t size, void* user) {
  int* remaining = user;
  if (*remaining == 0)
    return NULL;
  if (*remaining > 0)
    --*remaining;
  return malloc(size);
}

static void* test_reallocate(void* ptr, size_t size, void* user) {
  (void)user;
  return realloc(ptr, size);
}

static void test_release(void* ptr, void* user) {
  (void)user;
  free(ptr);
}

int main(void) {
  int remaining = -1;
  const datamunge_allocator allocator = {test_allocate, test_reallocate, test_release, &remaining};
  datamunge_set_allocator(&allocator);
  const int64_t bytes_before = datamunge_nn_live_memory_bytes();
  const int64_t buffers_before = datamunge_nn_live_storage_count();
  datamunge_compute_Context* cpu = NULL;
  CHECK_OK(datamunge_compute_Context_create((datamunge_compute_Device){DATAMUNGE_COMPUTE_CPU, 0}, 1, &cpu));
  int64_t shape[] = {2, 3};
  datamunge_nn_Tensor* tensor = NULL;
  for (int fail_at = 0; fail_at < 3; ++fail_at) {
    remaining = fail_at;
    CHECK_STATUS(datamunge_nn_Tensor_empty(cpu, shape, 2, DATAMUNGE_NN_INT32, &tensor), DATAMUNGE_NO_MEMORY);
    CHECK(tensor == NULL);
    CHECK(datamunge_compute_Context_live_bytes(cpu) == 0);
    CHECK(datamunge_nn_live_memory_bytes() == bytes_before);
    CHECK(datamunge_nn_live_storage_count() == buffers_before);
  }
  remaining = -1;
  CHECK_OK(datamunge_nn_Tensor_empty(cpu, shape, 2, DATAMUNGE_NN_INT32, &tensor));
  CHECK(datamunge_nn_live_memory_bytes() == bytes_before + 24);
  CHECK(datamunge_nn_live_storage_count() == buffers_before + 1);
  const datamunge_nn_TensorLayout layout = datamunge_nn_Tensor_layout(tensor);
  shape[0] = 4;
  CHECK(layout.shape[0] == 2 && layout.strides[0] == 3 && layout.strides[1] == 1);
  CHECK(layout.offset == 0 && layout.storage_bytes == 24 && layout.dtype == DATAMUNGE_NN_INT32);
  uint8_t* bytes = NULL;
  const int32_t data[] = {1, 2, 3, 4, 5, 6};
  CHECK_OK(datamunge_compute_Buffer_host_data(datamunge_nn_Tensor_buffer(tensor), &bytes));
  memcpy(bytes, data, sizeof data);

  double value = -1;
  const int64_t last[] = {-1, -1};
  CHECK_OK(datamunge_nn_Tensor_at(tensor, last, 2, &value));
  CHECK(value == 6);
  CHECK_STATUS(datamunge_nn_Tensor_at(tensor, last, 1, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_Tensor_at(tensor, (int64_t[]){-3, 0}, 2, &value), DATAMUNGE_OUT_OF_RANGE);
  CHECK(value == 6);

  datamunge_nn_Tensor* view = NULL;
  int64_t strides[] = {-3, 0};
  remaining = 0;
  CHECK_STATUS(datamunge_nn_Tensor_view(tensor, (int64_t[]){2, 4}, strides, 2, 3, &view), DATAMUNGE_NO_MEMORY);
  CHECK(view == NULL && datamunge_nn_live_storage_count() == buffers_before + 1);
  remaining = -1;
  CHECK_OK(datamunge_nn_Tensor_view(tensor, (int64_t[]){2, 4}, strides, 2, 3, &view));
  CHECK_STATUS(datamunge_nn_Tensor_view(tensor, (int64_t[]){2, 4}, strides, 2, 0, &view),
               DATAMUNGE_OUT_OF_RANGE);
  datamunge_nn_Tensor* second_view = NULL;
  CHECK_OK(datamunge_nn_Tensor_view(view, (int64_t[]){3}, (int64_t[]){1}, 1, 2, &second_view));
  strides[0] = 99;
  datamunge_nn_Tensor_retain(tensor);
  datamunge_nn_Tensor_release(tensor);
  datamunge_nn_Tensor_release(tensor);
  datamunge_compute_Context_release(cpu);
  CHECK(datamunge_nn_Tensor_layout(view).strides[0] == -3);
  CHECK_OK(datamunge_nn_Tensor_at(view, (int64_t[]){0, 3}, 2, &value));
  CHECK(value == 4);
  CHECK_OK(datamunge_nn_Tensor_at(view, last, 2, &value));
  CHECK(value == 1);
  datamunge_nn_Tensor_release(view);
  CHECK(datamunge_nn_live_memory_bytes() == bytes_before + 24);
  CHECK_OK(datamunge_nn_Tensor_at(second_view, (int64_t[]){-1}, 1, &value));
  CHECK(value == 5);
  datamunge_nn_Tensor_release(second_view);
  CHECK(datamunge_nn_live_memory_bytes() == bytes_before);
  CHECK(datamunge_nn_live_storage_count() == buffers_before);

  size_t offset = 15;
  const datamunge_nn_TensorLayout invalid = {
      (int64_t[]){3}, (int64_t[]){INT64_MIN}, 1, 0, 24, DATAMUNGE_NN_INT32};
  CHECK_STATUS(datamunge_nn_tensor_byte_offset(invalid, (int64_t[]){2}, 1, &offset), DATAMUNGE_OVERFLOW);
  CHECK(offset == 15);
  const datamunge_nn_TensorLayout scalar = {NULL, NULL, 0, 0, 8, DATAMUNGE_NN_FLOAT64};
  CHECK_OK(datamunge_nn_tensor_byte_offset(scalar, NULL, 0, &offset));
  CHECK(offset == 0);
  int64_t stride = 0;
  size_t nbytes = 0;
  CHECK_STATUS(datamunge_nn_tensor_dense_layout((int64_t[]){INT64_MAX}, 1, DATAMUNGE_NN_INT64, &stride, &nbytes),
               DATAMUNGE_OVERFLOW);
  CHECK_OK(datamunge_nn_tensor_dense_layout((int64_t[]){0}, 1, DATAMUNGE_NN_INT32, &stride, &nbytes));
  CHECK(stride == 1 && nbytes == 0);
  int64_t count = -1;
  CHECK_OK(datamunge_nn_tensor_arange_count(5, 0, -2, &count));
  CHECK(count == 3);
  CHECK_STATUS(datamunge_nn_tensor_arange_count(0, 1, 0, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_tensor_arange_count(0, 0x1p63, 1, &count), DATAMUNGE_OVERFLOW);
  int32_t range[3];
  CHECK_OK(datamunge_nn_tensor_write_arange(range, sizeof range, DATAMUNGE_NN_INT32, count, 5, -2));
  CHECK(range[0] == 5 && range[1] == 3 && range[2] == 1);
  CHECK_STATUS(datamunge_nn_tensor_write_arange(range, sizeof range, DATAMUNGE_NN_INT32, 4, 0, 1),
               DATAMUNGE_OUT_OF_RANGE);
  CHECK(range[0] == 5);
  CHECK_OK(datamunge_nn_tensor_write_arange(range, sizeof range, DATAMUNGE_NN_INT32, 3, -0x1p32, 0x1p32));
  CHECK(range[0] == INT32_MIN && range[1] == 0 && range[2] == INT32_MIN);
  float spaced[3];
  CHECK_OK(datamunge_nn_tensor_write_linspace(spaced, sizeof spaced, DATAMUNGE_NN_FLOAT32, 3, 1, 2));
  CHECK(spaced[0] == 1 && spaced[1] == 1.5f && spaced[2] == 2);
  CHECK_OK(datamunge_nn_tensor_write_linspace(spaced, sizeof spaced, DATAMUNGE_NN_FLOAT32, 1, 3, 9));
  CHECK(spaced[0] == 3);
  uint8_t eye[9] = {0};
  CHECK_OK(datamunge_nn_tensor_write_eye_diagonal(eye, sizeof eye, DATAMUNGE_NN_BOOL, 3));
  CHECK(memcmp(eye, (uint8_t[]){1, 0, 0, 0, 1, 0, 0, 0, 1}, sizeof eye) == 0);
  return check_finish();
}
