/** @file matmul_test.c
 *  @brief Native packed matrix products, broadcast plans and integer wraparound. */
#include <datamunge/nn/matmul.h>
#include "../check.h"

int main(void) {
  int64_t shape[4];
  datamunge_nn_MatmulPlan plan;
  const int64_t a_shape[] = {2, 1, 2, 3};
  const int64_t b_shape[] = {1, 3, 2, 3};
  CHECK_OK(datamunge_nn_matmul_plan(a_shape, 4, b_shape, 4, false, true, shape, &plan));
  CHECK(memcmp(shape, (int64_t[]){2, 3, 2, 2}, sizeof shape) == 0);
  CHECK(plan.count == 6 && plan.left_count == 2 && plan.right_count == 3);
  CHECK(!plan.matching_left && !plan.matching_right);
  const float a[] = {1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16};
  const float b[] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1};
  float c[24];
  CHECK_OK(datamunge_nn_matmul_packed(&plan, DATAMUNGE_NN_FLOAT32, a, b, c));
  CHECK(memcmp(c, (float[]){1,2,4,5, 3,1,6,4, 2,3,5,6,
                            11,12,14,15, 13,11,16,14, 12,13,15,16}, sizeof c) == 0);

  const int64_t l[] = {2, 1, 3, 2}, r[] = {1, 3, 2, 3};
  CHECK_OK(datamunge_nn_matmul_plan(l, 4, r, 4, true, true, shape, &plan));
  const int32_t ints[] = {1, 4, 2, 5, 3, 6, 11, 14, 12, 15, 13, 16};
  const int32_t masks[] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1};
  int32_t out[24];
  CHECK_OK(datamunge_nn_matmul_packed(&plan, DATAMUNGE_NN_INT32, ints, masks, out));
  for (size_t i = 0; i < 24; ++i)
    CHECK(out[i] == (int32_t)c[i]);

  const int64_t a_row[] = {1, 2}, b_col[] = {2, 1};
  CHECK_OK(datamunge_nn_matmul_plan(a_row, 2, b_col, 2, false, false, shape, &plan));
  const int64_t p[] = {INT64_MIN, INT64_MAX}, q[] = {3, INT64_MAX};
  int64_t scalar;
  CHECK_OK(datamunge_nn_matmul_packed(&plan, DATAMUNGE_NN_INT64, p, q, &scalar));
  CHECK(scalar == INT64_MIN + 1);
  CHECK_STATUS(datamunge_nn_matmul_packed(&plan, DATAMUNGE_NN_BOOL, p, q, &scalar), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_nn_matmul_plan((int64_t[]){1, 5}, 2, (int64_t[]){5, 1}, 2, false, false, shape, &plan));
  const int64_t long_p[] = {INT64_MIN, INT64_MAX, -1, -7, 3};
  const int64_t long_q[] = {3, INT64_MAX, 5, -2, 6};
  uint64_t reference = 0;
  for (size_t i = 0; i < 5; ++i)
    reference += (uint64_t)long_p[i] * (uint64_t)long_q[i];
  CHECK_OK(datamunge_nn_matmul_packed(&plan, DATAMUNGE_NN_INT64, long_p, long_q, &scalar));
  CHECK((uint64_t)scalar == reference);

  const int64_t zero_a[] = {2, 0}, zero_b[] = {0, 3};
  CHECK_OK(datamunge_nn_matmul_plan(zero_a, 2, zero_b, 2, false, false, shape, &plan));
  double zeros[] = {1, 1, -1, 2, 2, 2};
  CHECK_OK(datamunge_nn_matmul_packed(&plan, DATAMUNGE_NN_FLOAT64, NULL, NULL, zeros));
  CHECK(memcmp(zeros, (double[6]){0}, sizeof zeros) == 0);
  CHECK_STATUS(datamunge_nn_matmul_plan(a_row, 2, zero_b, 2, false, false, shape, &plan),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_matmul_plan(a_shape, 4, (int64_t[]){3, 3, 2, 3}, 4, false, true, shape, &plan),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_nn_matmul_plan((int64_t[]){0, INT64_MAX, 2}, 3, (int64_t[]){0, 2, 1}, 3,
                                  false, false, shape, &plan));
  CHECK(plan.count == 0 && plan.output_elements == 0);
  CHECK_OK(datamunge_nn_matmul_packed(&plan, DATAMUNGE_NN_FLOAT64, NULL, NULL, NULL));
  CHECK_STATUS(datamunge_nn_matmul_plan((int64_t[]){1, INT64_MAX, 2}, 3, (int64_t[]){1, 2, 1}, 3,
                                      false, false, shape, &plan), DATAMUNGE_OVERFLOW);
  return check_finish();
}
