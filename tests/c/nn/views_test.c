/** @file views_test.c
 *  @brief Verify checked window geometry, byte intervals and native gradient accumulation. */
#include <datamunge/nn/parallel.h>
#include <datamunge/nn/views.h>
#include <stdlib.h>
#include "../check.h"

int main(void) {
  const int64_t shape[] = {5, 3}, strides[] = {-3, 1};
  int64_t out_shape[3], out_strides[3];
  CHECK_OK(datamunge_nn_window_layout(shape, strides, 2, 0, 3, 2, out_shape, out_strides));
  CHECK(out_shape[0] == 2 && out_shape[1] == 3 && out_shape[2] == 3);
  CHECK(out_strides[0] == -6 && out_strides[1] == 1 && out_strides[2] == -3);
  CHECK_STATUS(datamunge_nn_window_layout(shape, strides, 2, 1, 4, 1, out_shape, out_strides),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_window_layout(shape, (int64_t[]){INT64_MAX, 1}, 2, 0, 1, 2,
               out_shape, out_strides), DATAMUNGE_OVERFLOW);

  size_t begin, end;
  CHECK_OK(datamunge_nn_view_interval((datamunge_nn_HostLayout){24 * 4, strides, 15}, 4,
      shape, 2, &begin, &end));
  CHECK(begin == 12 && end == 72);
  CHECK_OK(datamunge_nn_view_interval((datamunge_nn_HostLayout){0}, 8,
      (int64_t[]){3, 0}, 2, &begin, &end));
  CHECK(begin == 0 && end == 0);
  CHECK_STATUS(datamunge_nn_view_interval((datamunge_nn_HostLayout){24 * 4, strides, 11}, 4,
      shape, 2, &begin, &end), DATAMUNGE_OUT_OF_RANGE);

  const double gradient[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  double output[5] = {0};
  CHECK_OK(datamunge_nn_window_sum(gradient, (datamunge_nn_HostLayout){sizeof gradient, NULL, 0},
      output, sizeof output, DATAMUNGE_NN_FLOAT64, (int64_t[]){5}, 1, 0, 3, 1));
  const double expected[] = {1, 6, 15, 14, 9};
  CHECK(memcmp(output, expected, sizeof output) == 0);
  CHECK_OK(datamunge_nn_window_sum(gradient, (datamunge_nn_HostLayout){sizeof gradient, (int64_t[]){-3, -1}, 8},
      output, sizeof output, DATAMUNGE_NN_FLOAT64, (int64_t[]){5}, 1, 0, 3, 1));
  const double reversed[] = {10, 20, 30, 20, 10};
  CHECK(memcmp(output, reversed, sizeof output) == 0);
  CHECK_STATUS(datamunge_nn_window_sum(gradient, (datamunge_nn_HostLayout){sizeof gradient, (int64_t[]){-3, -1}, 7},
      output, sizeof output, DATAMUNGE_NN_FLOAT64, (int64_t[]){5}, 1, 0, 3, 1), DATAMUNGE_OUT_OF_RANGE);
  enum { outer = 30, axis = 512, inner = 5, windows = 255, size = 3 };
  const size_t big_input_count = outer * windows * inner * size;
  const size_t big_output_count = outer * axis * inner;
  float* big_input = malloc(big_input_count * sizeof *big_input);
  float* big_output = calloc(big_output_count, sizeof *big_output);
  CHECK(big_input && big_output);
  if (big_input && big_output) {
    for (size_t i = 0; i < big_input_count; ++i)
      big_input[i] = (float)(i % 37);
    CHECK_OK(datamunge_nn_set_num_threads(4));
    CHECK_OK(datamunge_nn_window_sum(big_input, (datamunge_nn_HostLayout){big_input_count * sizeof *big_input, NULL, 0},
        big_output, big_output_count * sizeof *big_output, DATAMUNGE_NN_FLOAT32, (int64_t[]){outer, axis, inner},
        3, 1, size, 2));
    for (size_t o = 0; o < outer; ++o)
      for (size_t a = 0; a < axis; ++a)
        for (size_t i = 0; i < inner; ++i) {
          float sum = 0;
          for (size_t k = 0; k < size; ++k)
            if (a >= k && (a-k) % 2 == 0 && (a-k) / 2 < windows)
              sum += big_input[((o * windows + (a-k)/2) * inner + i) * size + k];
          CHECK(big_output[(o*axis+a)*inner+i] == sum);
        }
    CHECK_OK(datamunge_nn_set_num_threads(1));
  }
  free(big_output);
  free(big_input);
  return check_finish();
}
