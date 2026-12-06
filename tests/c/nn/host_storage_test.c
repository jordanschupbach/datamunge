/** @file host_storage_test.c
 *  @brief CPU strided storage operations, including overlapping output and parallel packing. */
#include <datamunge/nn/host_storage.h>
#include <datamunge/nn/memory.h>
#include <datamunge/nn/parallel.h>

#include "../check.h"
#include <stdlib.h>

/** @brief Exercise the conversion matrix and bit, stride and numeric boundaries. */
static void casts(void) {
  const uint8_t b[] = {1};
  const int32_t i[] = {1};
  const int64_t l[] = {1};
  const float f[] = {1};
  const double d[] = {1};
  const void* values[] = {b, i, l, f, d};
  const size_t widths[] = {1, 4, 8, 4, 8};
  for (int from = 0; from < 5; ++from) {
    for (int to = 0; to < 5; ++to) {
      unsigned char out[8] = {0};
      CHECK_OK(datamunge_nn_host_cast(values[from], (datamunge_nn_HostLayout){widths[from], NULL, 0},
          from, out, sizeof out, to, NULL, 0));
      CHECK(memcmp(out, values[to], widths[to]) == 0);
    }
    double widened;
    CHECK_OK(datamunge_nn_host_read_f64(values[from], from, &widened));
    CHECK(widened == 1.0);
  }

  const double floating[] = {NAN, -INFINITY, INFINITY, -0.0, -2.75, 3.875, 0x1p31, -0x1p31, 0x1p63};
  int32_t output[9];
  CHECK_OK(datamunge_nn_host_cast(floating, (datamunge_nn_HostLayout){sizeof floating, NULL, 0},
      DATAMUNGE_NN_FLOAT64, output, sizeof output, DATAMUNGE_NN_INT32, (int64_t[]){9}, 1));
  const int32_t expected[] = {INT32_MIN, INT32_MIN, INT32_MIN, 0, -2, 3, INT32_MIN, INT32_MIN, INT32_MIN};
  CHECK(memcmp(expected, output, sizeof expected) == 0);

  const float boundaries[] = {NAN, 0x1.fffffep30f, 0x1p31f, -3.5f};
  CHECK_OK(datamunge_nn_host_cast(boundaries, (datamunge_nn_HostLayout){sizeof boundaries, NULL, 0},
      DATAMUNGE_NN_FLOAT32, output, sizeof output, DATAMUNGE_NN_INT32, (int64_t[]){4}, 1));
  CHECK(output[0] == INT32_MIN && output[1] == INT32_C(2147483520) &&
        output[2] == INT32_MIN && output[3] == -3);

  const int64_t narrow[] = {INT64_C(9007199254740993), -INT64_C(4294967295), INT64_MAX, INT64_MIN};
  CHECK_OK(datamunge_nn_host_cast(narrow, (datamunge_nn_HostLayout){sizeof narrow, (int64_t[]){-1}, 3},
      DATAMUNGE_NN_INT64, output, sizeof output, DATAMUNGE_NN_INT32, (int64_t[]){4}, 1));
  CHECK(output[0] == 0 && output[1] == -1 && output[2] == 1 && output[3] == 1);

  const float matrix[] = {-1, 2, 0, 3, 4, 5};
  int64_t wide[6];
  CHECK_OK(datamunge_nn_host_cast(matrix, (datamunge_nn_HostLayout){sizeof matrix, (int64_t[]){-1, 3}, 2},
      DATAMUNGE_NN_FLOAT32, wide, sizeof wide, DATAMUNGE_NN_INT64, (int64_t[]){3, 2}, 2));
  const int64_t wide_expected[] = {0, 5, 2, 4, -1, 3};
  CHECK(memcmp(wide, wide_expected, sizeof wide) == 0);
  CHECK_STATUS(datamunge_nn_host_cast(matrix, (datamunge_nn_HostLayout){sizeof matrix, NULL, 0},
      DATAMUNGE_NN_FLOAT32, wide, sizeof wide - 1, DATAMUNGE_NN_INT64, (int64_t[]){3, 2}, 2),
      DATAMUNGE_OUT_OF_RANGE);
  CHECK_STATUS(datamunge_nn_host_cast(matrix, (datamunge_nn_HostLayout){sizeof matrix, NULL, 0},
      -1, wide, sizeof wide, DATAMUNGE_NN_INT64, (int64_t[]){3, 2}, 2), DATAMUNGE_INVALID_ARGUMENT);
}

/** @brief Test aliasing copies and accounting for the pre-broadcast source snapshot. */
static void snapshots(void) {
  int32_t data[] = {1, 2, 3, 4, 5, 6};
  const datamunge_nn_HostLayout source = {sizeof data, (int64_t[]){-1}, 2};
  const datamunge_nn_HostLayout target = {sizeof data, NULL, 0};
  const int64_t before = datamunge_nn_live_memory_bytes();
  const int64_t total = datamunge_nn_total_allocated_bytes();
  CHECK_OK(datamunge_nn_host_copy_snapshot(data, source, (int64_t[]){3}, 1, data, target,
      (int64_t[]){2, 3}, 2, sizeof *data));
  CHECK(memcmp(data, (int32_t[]){3, 2, 1, 3, 2, 1}, sizeof data) == 0);
  CHECK(datamunge_nn_live_memory_bytes() == before);
  CHECK(datamunge_nn_total_allocated_bytes() == total + 3 * (int64_t)sizeof *data);
  const datamunge_nn_HostLayout repeated = {sizeof data, (int64_t[]){0, -1}, 2};
  CHECK_OK(datamunge_nn_host_copy_snapshot(data, target, (int64_t[]){2, 3}, 2, data, repeated,
      (int64_t[]){2, 3}, 2, sizeof *data));
  CHECK(memcmp(data, (int32_t[]){1, 2, 3, 3, 2, 1}, sizeof data) == 0);
  const datamunge_nn_HostLayout short_target = {sizeof data - 1, NULL, 0};
  CHECK_STATUS(datamunge_nn_host_copy_snapshot(data, source, (int64_t[]){3}, 1, data, short_target,
      (int64_t[]){2, 3}, 2, sizeof *data), DATAMUNGE_OUT_OF_RANGE);
  CHECK(memcmp(data, (int32_t[]){1, 2, 3, 3, 2, 1}, sizeof data) == 0);
  CHECK(datamunge_nn_live_memory_bytes() == before);
}

int main(void) {
  const uint32_t data[] = {0x7f800001u, 0, 0x80000000u, 3, 4, 5};
  uint32_t packed[6];
  const int64_t matrix[] = {3, 2}, transposed[] = {1, 3};
  CHECK_OK(datamunge_nn_host_pack(data, (datamunge_nn_HostLayout){sizeof data, transposed, 0},
      packed, sizeof packed, 4, matrix, 2));
  const uint32_t expected[] = {data[0], data[3], data[1], data[4], data[2], data[5]};
  CHECK(memcmp(packed, expected, sizeof packed) == 0);

  const int64_t source[] = {-1, 0}, reversed[] = {-2, -1};
  CHECK_OK(datamunge_nn_host_copy(data, (datamunge_nn_HostLayout){sizeof data, source, 2},
      packed, (datamunge_nn_HostLayout){sizeof packed, reversed, 5}, 4, matrix, 2));
  CHECK(packed[0] == data[0] && packed[1] == data[0] && packed[2] == data[1] &&
        packed[3] == data[1] && packed[4] == data[2] && packed[5] == data[2]);

  const int64_t repeated[] = {0, 1};
  CHECK_OK(datamunge_nn_host_copy(data, (datamunge_nn_HostLayout){sizeof data, NULL, 0},
      packed, (datamunge_nn_HostLayout){sizeof packed, repeated, 1}, 4, matrix, 2));
  CHECK(packed[1] == data[4] && packed[2] == data[5]);
  CHECK_OK(datamunge_nn_host_fill(packed, (datamunge_nn_HostLayout){sizeof packed, reversed, 5},
      &packed[1], 4, matrix, 2));
  for (size_t i = 0; i < 6; ++i)
    CHECK(packed[i] == data[4]);

  const uint64_t pattern = UINT64_C(0x7ff8000000001234);
  uint64_t scalar = 0;
  CHECK_OK(datamunge_nn_host_fill(&scalar, (datamunge_nn_HostLayout){sizeof scalar, NULL, 0},
      &pattern, sizeof scalar, NULL, 0));
  CHECK(scalar == pattern);
  CHECK_OK(datamunge_nn_host_pack(NULL, (datamunge_nn_HostLayout){0}, NULL, 0, 1,
      (int64_t[]){0, 4}, 2));
  CHECK_STATUS(datamunge_nn_host_pack(NULL, (datamunge_nn_HostLayout){0}, NULL, 0, 1,
      (int64_t[]){0, -1}, 2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_host_pack(packed, (datamunge_nn_HostLayout){sizeof packed, NULL, 0},
      packed + 1, sizeof packed - 4, 4, (int64_t[]){3}, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_host_pack(data, (datamunge_nn_HostLayout){sizeof data, reversed, 0},
      packed, sizeof packed, 4, matrix, 2), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STATUS(datamunge_nn_host_fill(packed, (datamunge_nn_HostLayout){sizeof packed, NULL, 0},
      data, 3, matrix, 2), DATAMUNGE_INVALID_ARGUMENT);

  int64_t axes[20], strides[20];
  for (size_t i = 0; i < 20; ++i) {
    axes[i] = 1;
    strides[i] = INT64_MIN;
  }
  axes[0] = 2;
  axes[19] = 3;
  strides[0] = 1;
  strides[19] = 2;
  CHECK_OK(datamunge_nn_host_pack(data, (datamunge_nn_HostLayout){sizeof data, strides, 0},
      packed, sizeof packed, 4, axes, 20));
  const uint32_t high_rank[] = {data[0], data[2], data[4], data[1], data[3], data[5]};
  CHECK(memcmp(packed, high_rank, sizeof packed) == 0);

  enum { n = 257, m = 259, count = n * m };
  uint8_t* large = malloc(count), *out = malloc(count);
  CHECK(large && out);
  if (large && out) {
    for (size_t i = 0; i < count; ++i)
      large[i] = (uint8_t)(i * 5 + 7);
    CHECK_OK(datamunge_nn_set_num_threads(4));
    CHECK_OK(datamunge_nn_host_pack(large, (datamunge_nn_HostLayout){count, (int64_t[]){-1, n}, n - 1},
        out, count, 1, (int64_t[]){n, m}, 2));
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < m; ++j)
        CHECK(out[i*m+j] == large[j*n+n-1-i]);
    CHECK_OK(datamunge_nn_host_pack(large, (datamunge_nn_HostLayout){count, (int64_t[]){1, n}, 0},
        out, count, 1, (int64_t[]){n, m}, 2));
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < m; ++j)
        CHECK(out[i*m+j] == large[j*n+i]);
    CHECK_OK(datamunge_nn_host_pack(large, (datamunge_nn_HostLayout){count, (int64_t[]){-1}, count-1},
        out, count, 1, (int64_t[]){count}, 1));
    for (size_t i = 0; i < count; ++i)
      CHECK(out[i] == large[count-1-i]);
    CHECK_OK(datamunge_nn_host_pack(large, (datamunge_nn_HostLayout){count, NULL, 0},
        out, count, 1, (int64_t[]){count}, 1));
    CHECK(memcmp(out, large, count) == 0);
    int32_t* converted = malloc(count * sizeof *converted);
    CHECK(converted != NULL);
    if (converted) {
      for (size_t i = 0; i < count; ++i)
        large[i] = large[i] != 0;
      CHECK_OK(datamunge_nn_host_cast(large, (datamunge_nn_HostLayout){count, (int64_t[]){1, n}, 0},
          DATAMUNGE_NN_BOOL, converted, count * sizeof *converted, DATAMUNGE_NN_INT32,
          (int64_t[]){n, m}, 2));
      for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < m; ++j)
          CHECK(converted[i*m+j] == large[j*n+i]);
      free(converted);
    }
    CHECK_OK(datamunge_nn_set_num_threads(1));
  }
  free(large);
  free(out);
  casts();
  snapshots();
  return check_finish();
}
