/** @file dtype_test.c
 *  @brief Verify native dtype names, widths, classifications, and promotion. */
#include <datamunge/nn/dtype.h>
#include "../check.h"
#include <limits.h>

int main(void) {
  const char* names[] = {"bool", "int32", "int64", "float32", "float64"};
  const size_t widths[] = {1, 4, 8, 4, 8};
  for (int i = 0; i < 5; ++i) {
    CHECK_STR(datamunge_nn_dtype_name(i), names[i]);
    CHECK(datamunge_nn_dtype_size(i) == widths[i]);
    CHECK(datamunge_nn_dtype_is_floating(i) == (i >= 3));
    CHECK(datamunge_nn_dtype_is_integral(i) == (i == 1 || i == 2));
    CHECK(datamunge_nn_dtype_to_floating(i) == (i >= 3 ? i : 3));
    for (int j = 0; j < 5; ++j)
      CHECK(datamunge_nn_dtype_promote(i, j) == (i > j ? i : j));
  }
  CHECK_STR(datamunge_nn_dtype_name(INT_MIN), "unknown");
  CHECK_STR(datamunge_nn_dtype_name(INT_MAX), "unknown");
  CHECK(datamunge_nn_dtype_size(-1) == 0);
  CHECK(datamunge_nn_dtype_size(5) == 0);
  uint8_t pattern[8] = {0};
  CHECK_OK(datamunge_nn_dtype_scalar_pattern(DATAMUNGE_NN_BOOL, NAN, true, pattern));
  CHECK(pattern[0] == 1);
  CHECK_OK(datamunge_nn_dtype_scalar_pattern(DATAMUNGE_NN_INT32, -3.75, true, pattern));
  int32_t i32;
  memcpy(&i32, pattern, sizeof i32);
  CHECK(i32 == -3);
  CHECK_STATUS(datamunge_nn_dtype_scalar_pattern(DATAMUNGE_NN_INT32, 0x1p31, true, pattern),
               DATAMUNGE_INVALID_ARGUMENT);
  memcpy(&i32, pattern, sizeof i32);
  CHECK(i32 == -3);
  CHECK_OK(datamunge_nn_dtype_scalar_pattern(DATAMUNGE_NN_INT64, INFINITY, false, pattern));
  int64_t i64;
  memcpy(&i64, pattern, sizeof i64);
  CHECK(i64 == INT64_MIN);
  CHECK_OK(datamunge_nn_dtype_scalar_pattern(DATAMUNGE_NN_FLOAT32, -0.0, true, pattern));
  float f;
  memcpy(&f, pattern, sizeof f);
  CHECK(f == 0.0f && signbit(f));
  CHECK_STATUS(datamunge_nn_dtype_scalar_pattern(-1, 0.0, false, pattern), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
