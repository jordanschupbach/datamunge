/** @file index_test.c
 *  @brief Native tests for indexing, duplicate accumulation and one-hot writes. */
#include <datamunge/nn/index.h>
#include "../check.h"

int main(void) {
  const int64_t indices[] = {-1, -3, 2, 0};
  int64_t resolved[4] = {0};
  CHECK_OK(datamunge_nn_resolve_indices(indices, resolved, 4, 3, false, "gather"));
  CHECK(resolved[0] == 2 && resolved[1] == 0 && resolved[2] == 2 && resolved[3] == 0);
  CHECK_STATUS(datamunge_nn_resolve_indices(indices, resolved, 4, 2, false, "gather"), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "gather: index -3 out of range for axis of size 2");
  CHECK_OK(datamunge_nn_resolve_indices(indices, resolved, 4, 3, true, "scatter"));
  CHECK(resolved[0] == -1 && resolved[1] == -1 && resolved[2] == 2 && resolved[3] == 0);
  const uint32_t packed[] = {0x7fc01234, 1, 2, 3, 4, 5};
  uint32_t gathered[8];
  CHECK_OK(datamunge_nn_gather_blocks(packed, gathered, 1, 3, 2, resolved, 4, 4));
  CHECK(gathered[0] == 0 && gathered[2] == 0 && gathered[4] == 4 && gathered[5] == 5 &&
        gathered[6] == 0x7fc01234 && gathered[7] == 1);
  CHECK_OK(datamunge_nn_gather_blocks(NULL, gathered, 1, 0, 2, (int64_t[]){-1}, 1, 4));
  CHECK(gathered[0] == 0 && gathered[1] == 0);
  CHECK_STATUS(datamunge_nn_gather_blocks(packed, gathered, 1, 3, 2, (int64_t[]){3}, 1, 4),
               DATAMUNGE_OUT_OF_RANGE);
  CHECK_STATUS(datamunge_nn_gather_blocks(packed, gathered, SIZE_MAX, 3, 2, resolved, 4, 4),
               DATAMUNGE_OVERFLOW);

  const double updates[] = {1e20, 1, -1e20, 5, 7, 3, 2, 4};
  double sums[] = {0, 0, 0, 0};
  CHECK_OK(datamunge_nn_scatter_blocks(updates, sums, 1, 2, 2, (int64_t[]){0, 0, 0, 1}, 4,
                                      DATAMUNGE_NN_FLOAT64));
  CHECK(sums[0] == 7 && sums[1] == 9 && sums[2] == 2 && sums[3] == 4);
  const uint8_t flags[] = {1, 0, 0, 1, 1, 1};
  uint8_t included[] = {0, 0};
  CHECK_OK(datamunge_nn_scatter_blocks(flags, included, 1, 1, 2, (int64_t[]){0, 0, -1}, 3,
                                      DATAMUNGE_NN_BOOL));
  CHECK(included[0] == 1 && included[1] == 1);

  CHECK_OK(datamunge_nn_flatten_indices((int64_t[]){0, 1, 1, 2}, (int64_t[]){2, 3}, 2, 2, resolved, "gather_nd"));
  CHECK(resolved[0] == 1 && resolved[1] == 5);
  CHECK_OK(datamunge_nn_flatten_indices(NULL, NULL, 2, 0, resolved, "gather_nd"));
  CHECK(resolved[0] == 0 && resolved[1] == 0);
  CHECK_STATUS(datamunge_nn_flatten_indices((int64_t[]){1, 3}, (int64_t[]){2, 3}, 1, 2,
               resolved, "gather_nd"), DATAMUNGE_OUT_OF_RANGE);

  int32_t hot[] = {-1, -1, -1, -1, -1, -1};
  CHECK_OK(datamunge_nn_write_one_hot((int64_t[]){1, -1, 0}, 3, 2, 3.75, DATAMUNGE_NN_INT32, hot));
  CHECK(hot[0] == -1 && hot[1] == 3 && hot[2] == -1 && hot[3] == -1 && hot[4] == 3 && hot[5] == -1);
  const int64_t exact[] = {INT64_C(9007199254740993), INT64_C(9007199254740992), INT64_C(9007199254740993), 3};
  int64_t order[4];
  CHECK_OK(datamunge_nn_sort_indices(exact, 1, 4, 4, DATAMUNGE_NN_INT64, false, order));
  CHECK(order[0] == 3 && order[1] == 1 && order[2] == 0 && order[3] == 2);
  CHECK_OK(datamunge_nn_sort_indices(exact, 1, 4, 2, DATAMUNGE_NN_INT64, true, order));
  CHECK(order[0] == 0 && order[1] == 2);
  const double floats[] = {NAN, -0.0, 0.0, NAN, -1.0, INFINITY};
  int64_t order_float[6];
  CHECK_OK(datamunge_nn_sort_indices(floats, 1, 6, 6, DATAMUNGE_NN_FLOAT64, false, order_float));
  const int64_t asc[] = {4, 1, 2, 5, 0, 3};
  CHECK(memcmp(order_float, asc, sizeof asc) == 0);
  CHECK_OK(datamunge_nn_sort_indices(floats, 1, 6, 5, DATAMUNGE_NN_FLOAT64, true, order_float));
  const int64_t desc[] = {5, 1, 2, 4, 0};
  CHECK(memcmp(order_float, desc, sizeof desc) == 0);
  int64_t local[] = {2, 0, 1, 2};
  CHECK_OK(datamunge_nn_rebase_indices(local, 2, 3, 2, local));
  CHECK(local[0] == 2 && local[1] == 0 && local[2] == 4 && local[3] == 5);

  return check_finish();
}
