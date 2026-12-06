/** @file channel_pruning_test.c
 *  @brief Exercise native convolution channel ranking, signed strides, and finite inputs. */

#include <datamunge/base/alloc.h>
#include <datamunge/nn/channel_pruning.h>
#include <math.h>
#include <string.h>

#include "../check.h"

int main(void) {
  float                   inputs[]        = {1, -3, 5, 2, -2, 0, -4, -1};
  float                   bias_values[]   = {1, 2, 3, 4};
  const float             second_values[] = {1, 1, 1, 1};
  const int64_t           first_shape[] = {1, 2, 1, 4}, first_stride[] = {8, 4, 4, -1};
  const int64_t           second_shape[] = {1, 1, 4, 1}, bias_shape[] = {4};
  datamunge_nn_PruneInput first = {
      inputs, {first_shape, NULL, 4, 0, sizeof inputs, DATAMUNGE_NN_FLOAT32}};
  const datamunge_nn_PruneInput bias = {
      bias_values, {bias_shape, NULL, 1, 0, sizeof bias_values, DATAMUNGE_NN_FLOAT32}};
  const datamunge_nn_PruneInput second = {
      second_values, {second_shape, NULL, 4, 0, sizeof second_values, DATAMUNGE_NN_FLOAT32}};

  int32_t* kept = NULL;
  CHECK_OK(datamunge_nn_prune_conv_channels(first, bias, second, 4, &kept));
  const int32_t order[] = {2, 0, 1, 3};
  CHECK(kept && memcmp(kept, order, sizeof order) == 0);
  datamunge_free(kept);
  kept                 = NULL;
  first.layout.strides = first_stride;
  first.layout.offset  = 3;
  CHECK_OK(datamunge_nn_prune_conv_channels(first, bias, second, 3, &kept));
  const int32_t reversed[] = {1, 0, 2};
  CHECK(kept && memcmp(kept, reversed, sizeof reversed) == 0);
  datamunge_free(kept);
  kept           = NULL;
  bias_values[2] = INFINITY;
  CHECK(
      datamunge_nn_prune_conv_channels(first, bias, second, 3, &kept) ==
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(kept == NULL);
  bias_values[2] = 3;
  CHECK(
      datamunge_nn_prune_conv_channels(first, bias, second, 5, &kept) ==
      DATAMUNGE_INVALID_ARGUMENT);
  first.layout.offset = 2;
  CHECK(datamunge_nn_prune_conv_channels(first, bias, second, 1, &kept) == DATAMUNGE_OUT_OF_RANGE);
  double wide_values[129]                    = {0};
  wide_values[128]                           = -2;
  const int64_t                 wide_first[] = {1, 1, 1, 129}, wide_second[] = {1, 1, 129, 1};
  const int64_t                 wide_bias[] = {129};
  const datamunge_nn_PruneInput full        = {
      wide_values, {wide_first, NULL, 4, 0, sizeof wide_values, DATAMUNGE_NN_FLOAT64}};
  const datamunge_nn_PruneInput full_bias = {
      wide_values, {wide_bias, NULL, 1, 0, sizeof wide_values, DATAMUNGE_NN_FLOAT64}};
  const datamunge_nn_PruneInput full_second = {
      wide_values, {wide_second, NULL, 4, 0, sizeof wide_values, DATAMUNGE_NN_FLOAT64}};
  CHECK_OK(datamunge_nn_prune_conv_channels(full, full_bias, full_second, 129, &kept));
  CHECK(kept && kept[0] == 128);
  for (int32_t i = 1; i < 129 && kept; ++i)
    CHECK(kept[i] == i - 1);
  datamunge_free(kept);
  return check_finish();
}
