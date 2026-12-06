/** @file convert_test.c
 *  @brief Round trips and view conversion between NN buffers and linear algebra tensors. */
#include <datamunge/nn/convert.h>
#include "../check.h"

int main(void) {
  const int64_t dims[] = {2, 3}, steps[] = {1, 2};
  const int64_t values[] = {INT64_MIN, 2, INT64_C(9007199254740993), -4, 5, 6};
  datamunge_linalg_Tensor* tensor = NULL;
  CHECK_OK(datamunge_nn_to_linalg(values, (datamunge_nn_HostLayout){sizeof values, steps, 0},
      DATAMUNGE_NN_INT64, dims, 2, &tensor));
  CHECK(tensor != NULL && datamunge_linalg_Tensor_dtype(tensor) == DATAMUNGE_LINALG_TENSOR_FLOAT64);
  int64_t shape[2];
  int dtype;
  CHECK_OK(datamunge_nn_from_linalg_shape(tensor, shape, 2, &dtype));
  CHECK(shape[0] == 2 && shape[1] == 3 && dtype == DATAMUNGE_NN_FLOAT64);
  double result[6];
  CHECK_OK(datamunge_nn_from_linalg_copy(tensor, result, sizeof result));
  const double expected[] = {(double)INT64_MIN, 0x1p53, 5, 2, -4, 6};
  CHECK(memcmp(result, expected, sizeof result) == 0);
  CHECK_STATUS(datamunge_nn_from_linalg_shape(tensor, shape, 1, &dtype), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_from_linalg_copy(tensor, result, sizeof result - 1), DATAMUNGE_OUT_OF_RANGE);
  datamunge_linalg_Tensor_free(tensor);

  const uint8_t flags[] = {1, 0, 1, 0};
  CHECK_OK(datamunge_nn_to_linalg(flags, (datamunge_nn_HostLayout){sizeof flags, (int64_t[]){-1}, 3},
      DATAMUNGE_NN_BOOL, (int64_t[]){4}, 1, &tensor));
  CHECK_OK(datamunge_nn_from_linalg_shape(tensor, shape, 1, &dtype));
  CHECK(shape[0] == 4 && dtype == DATAMUNGE_NN_BOOL);
  uint8_t got[4];
  CHECK_OK(datamunge_nn_from_linalg_copy(tensor, got, sizeof got));
  CHECK(got[0] == 0 && got[1] == 1 && got[2] == 0 && got[3] == 1);
  datamunge_linalg_Tensor_free(tensor);

  const float scalar = 1.75f;
  CHECK_OK(datamunge_nn_to_linalg(&scalar, (datamunge_nn_HostLayout){sizeof scalar, NULL, 0},
      DATAMUNGE_NN_FLOAT32, NULL, 0, &tensor));
  CHECK_OK(datamunge_nn_from_linalg_shape(tensor, NULL, 0, &dtype));
  CHECK_OK(datamunge_nn_from_linalg_copy(tensor, result, sizeof result));
  CHECK(result[0] == 1.75);
  datamunge_linalg_Tensor_free(tensor);

  CHECK_OK(datamunge_nn_to_linalg(NULL, (datamunge_nn_HostLayout){0}, DATAMUNGE_NN_INT32,
      (int64_t[]){2, 0}, 2, &tensor));
  CHECK_OK(datamunge_nn_from_linalg_copy(tensor, NULL, 0));
  CHECK(datamunge_linalg_Tensor_size(tensor) == 0);
  datamunge_linalg_Tensor_free(tensor);

  CHECK_STATUS(datamunge_nn_to_linalg(values, (datamunge_nn_HostLayout){0}, DATAMUNGE_NN_INT64,
      dims, 2, &tensor), DATAMUNGE_OUT_OF_RANGE);
  CHECK(tensor == NULL);
  CHECK_OK(datamunge_linalg_Tensor_create(NULL, 0, DATAMUNGE_LINALG_TENSOR_STRING, &tensor));
  CHECK_STATUS(datamunge_nn_from_linalg_shape(tensor, NULL, 0, &dtype), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_from_linalg_copy(tensor, result, sizeof result), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_linalg_Tensor_free(tensor);

  return check_finish();
}
