/** @file channel_pruning.h
 *  @brief Select intermediate convolution channels by filter L1 norm. */
#ifndef DATAMUNGE_NN_CHANNEL_PRUNING_H
#define DATAMUNGE_NN_CHANNEL_PRUNING_H

#include <datamunge/nn/tensor.h>

DATAMUNGE_C_BEGIN

/** @brief Read-only floating CPU tensor view for channel selection. */
typedef struct datamunge_nn_PruneInput {
  const void* storage; /**< Storage origin, with at least layout.storage_bytes readable bytes. */
  datamunge_nn_TensorLayout layout; /**< Geometry, signed element strides and dtype. */
} datamunge_nn_PruneInput;

/** @brief Select intermediate convolution channels in descending order of filter L1 norm.
 *  Equal scores retain the lower channel index. The indices select the output channels of the
 *  first kernel and bias, and the input channels of the second kernel.
 *  @param first First kernel [height, width, inputs, hidden].
 *  @param bias First convolution bias [hidden].
 *  @param second Second kernel [height, width, hidden, outputs].
 *  @param keep Number of indices to retain, between one and hidden inclusive.
 *  @param out Receives keep indices on success. Release the array with datamunge_free().
 *  @return DATAMUNGE_OK, an invalid input or view, or a workspace error.
 *  @par Example
 *  @code{.c}
 *  const float values[] = {1, 3}, zeros[] = {0, 0};
 *  const int64_t first_dims[] = {1, 1, 1, 2}, second_dims[] = {1, 1, 2, 1};
 *  const int64_t bias_dims[] = {2};
 *  datamunge_nn_PruneInput first = {values, {first_dims, NULL, 4, 0, sizeof values,
 * DATAMUNGE_NN_FLOAT32}}; datamunge_nn_PruneInput bias = {zeros, {bias_dims, NULL, 1, 0, sizeof
 * zeros, DATAMUNGE_NN_FLOAT32}}; datamunge_nn_PruneInput second = {values, {second_dims, NULL, 4,
 * 0, sizeof values, DATAMUNGE_NN_FLOAT32}}; int32_t* kept = NULL;
 *  datamunge_nn_prune_conv_channels(first, bias, second, 1, &kept); // kept[0] == 1
 *  datamunge_free(kept);
 *  @endcode
 *  @par References
 *  - Li et al. (2017), Pruning Filters for Efficient ConvNets. https://arxiv.org/abs/1608.08710
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_prune_conv_channels(
    datamunge_nn_PruneInput first,
    datamunge_nn_PruneInput bias,
    datamunge_nn_PruneInput second,
    int64_t                 keep,
    int32_t**               out);

DATAMUNGE_C_END
#endif
