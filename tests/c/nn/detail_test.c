/** @file detail_test.c
 *  @brief Check the common row pitch used by dense tensor kernels. */

#include <datamunge/nn/detail.h>

#include "../check.h"

int main(void) {
  CHECK(datamunge_nn_uniform_row_stride(NULL, NULL, 0) == -1);
  CHECK(datamunge_nn_uniform_row_stride((int64_t[]){7}, NULL, 1) == -1);
  CHECK(datamunge_nn_uniform_row_stride(NULL, (int64_t[]){1}, 1) == -1);
  CHECK(datamunge_nn_uniform_row_stride((int64_t[]){7}, (int64_t[]){1}, 1) == 7);
  CHECK(datamunge_nn_uniform_row_stride((int64_t[]){0}, (int64_t[]){1}, 1) == 0);
  CHECK(datamunge_nn_uniform_row_stride((int64_t[]){7}, (int64_t[]){-1}, 1) == -1);
  CHECK(datamunge_nn_uniform_row_stride((int64_t[]){-1}, (int64_t[]){1}, 1) == -1);
  CHECK(datamunge_nn_uniform_row_stride((int64_t[]){2, 3, 4}, (int64_t[]){24, 8, 1}, 3) == 8);
  CHECK(datamunge_nn_uniform_row_stride((int64_t[]){2, 3, 4}, (int64_t[]){12, 4, 1}, 3) == 4);
  CHECK(datamunge_nn_uniform_row_stride((int64_t[]){2, 3, 4}, (int64_t[]){23, 8, 1}, 3) == -1);
  CHECK(datamunge_nn_uniform_row_stride((int64_t[]){2, 3, 4}, (int64_t[]){-24, 8, 1}, 3) == -1);
  CHECK(datamunge_nn_uniform_row_stride((int64_t[]){2, 3, 4}, (int64_t[]){9, 3, 1}, 3) == -1);
  CHECK(datamunge_nn_uniform_row_stride((int64_t[]){2, 3, 4}, (int64_t[]){24, 8, 0}, 3) == -1);
  CHECK(datamunge_nn_uniform_row_stride((int64_t[]){2, 0, 4}, (int64_t[]){0, 8, 1}, 3) == 8);
  CHECK(datamunge_nn_uniform_row_stride((int64_t[]){2, 0, 4}, (int64_t[]){8, 8, 1}, 3) == -1);
  CHECK(datamunge_nn_uniform_row_stride((int64_t[]){2, 4, 0}, (int64_t[]){0, 0, 1}, 3) == 0);
  CHECK(
      datamunge_nn_uniform_row_stride(
          (int64_t[]){1, 1, 1}, (int64_t[]){INT64_MAX, INT64_MAX, 1}, 3) == INT64_MAX);
  CHECK(
      datamunge_nn_uniform_row_stride((int64_t[]){1, 0, 1}, (int64_t[]){0, INT64_MAX, 1}, 3) ==
      INT64_MAX);
  CHECK(
      datamunge_nn_uniform_row_stride((int64_t[]){1, 2, 1}, (int64_t[]){-2, INT64_MAX, 1}, 3) ==
      -1);
  CHECK(
      datamunge_nn_uniform_row_stride((int64_t[]){2, 3, 4, 5}, (int64_t[]){60, 20, 5, 1}, 4) == 5);
  CHECK(
      datamunge_nn_uniform_row_stride((int64_t[]){2, 3, 4, 5}, (int64_t[]){61, 20, 5, 1}, 4) == -1);
  CHECK(datamunge_nn_uniform_row_stride((int64_t[]){-1, 4}, (int64_t[]){4, 1}, 2) == -1);
  CHECK(datamunge_nn_uniform_row_stride((int64_t[]){2, -3, 4}, (int64_t[]){-24, 8, 1}, 3) == -1);
  return check_finish();
}
