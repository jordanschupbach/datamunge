/** @file kernel_test.c
 *  @brief Native ordered and compensated floating sums and error bounds. */
#include <datamunge/nn/kernel.h>

#include "../check.h"

int main(void) {
  float values[65] = {1.0f};
  for (size_t i = 1; i < 65; ++i)
    values[i] = 0x1p-25f;
  float sum;
  CHECK_OK(datamunge_nn_sum_f32(values, 65, DATAMUNGE_NN_SUM_NAIVE, &sum));
  CHECK(sum == 1.0f);
  CHECK_OK(datamunge_nn_sum_f32(values, 65, DATAMUNGE_NN_SUM_PAIRWISE, &sum));
  CHECK(sum > 1.0f && sum <= 1.0f + 0x1p-19f);
  CHECK_OK(datamunge_nn_sum_f32(values, 65, DATAMUNGE_NN_SUM_KAHAN, &sum));
  CHECK(sum == 1.0f + 0x1p-19f);
  CHECK_OK(datamunge_nn_sum_f32(values, 65, DATAMUNGE_NN_SUM_WIDE_ACCUMULATOR, &sum));
  CHECK(sum == 1.0f + 0x1p-19f);
  CHECK_OK(datamunge_nn_sum_f32(NULL, -3, DATAMUNGE_NN_SUM_PAIRWISE, &sum));
  CHECK(sum == 0.0f);
  CHECK_STATUS(
      datamunge_nn_sum_f32(NULL, 1, DATAMUNGE_NN_SUM_PAIRWISE, &sum), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_sum_f32(values, 1, (datamunge_nn_Summation)111, &sum),
      DATAMUNGE_INVALID_ARGUMENT);

  const volatile double d[] = {1.0, 2.0, 3.0};
  double                result;
  CHECK_OK(datamunge_nn_sum_f64_volatile(d, 3, DATAMUNGE_NN_SUM_PAIRWISE, &result));
  CHECK(result == 6.0);
  long double wide;
  CHECK_OK(datamunge_nn_sum_fld((long double[]){1.0L, 0x1p-60L}, 2, DATAMUNGE_NN_SUM_NAIVE, &wide));
  CHECK(wide == 1.0L + 0x1p-60L);
  CHECK_OK(datamunge_nn_sum_fld(
      (long double[]){1.0L, 0x1p-60L}, 2, DATAMUNGE_NN_SUM_WIDE_ACCUMULATOR, &wide));
  CHECK(wide == 1.0L);

  const double u = 0x1p-24;
  CHECK_OK(datamunge_nn_summation_error_bound(
      DATAMUNGE_NN_SUM_PAIRWISE, 1024, DATAMUNGE_NN_FLOAT32, &result));
  CHECK(result == 17 * u / (1 - 17 * u));
  CHECK_OK(datamunge_nn_summation_error_bound(
      DATAMUNGE_NN_SUM_NAIVE, 1 << 25, DATAMUNGE_NN_FLOAT32, &result));
  CHECK(isinf(result) && result > 0);
  CHECK_STATUS(
      datamunge_nn_summation_error_bound(DATAMUNGE_NN_SUM_NAIVE, 0, DATAMUNGE_NN_BOOL, &result),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "summation_error_bound: n must be at least 1");
  CHECK_STATUS(
      datamunge_nn_summation_error_bound(DATAMUNGE_NN_SUM_NAIVE, 1, DATAMUNGE_NN_BOOL, &result),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "summation_error_bound: expected float32 or float64, got bool");
  CHECK_STR(datamunge_nn_summation_name(DATAMUNGE_NN_SUM_WIDE_ACCUMULATOR), "wide accumulator");
  CHECK_STR(datamunge_nn_summation_name((datamunge_nn_Summation)111), "unknown");
  return check_finish();
}
