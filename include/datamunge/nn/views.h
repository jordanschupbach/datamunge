/** @file views.h
 *  @brief Tensor view geometry and sliding-window gradient accumulation. */
#ifndef DATAMUNGE_NN_VIEWS_H
#define DATAMUNGE_NN_VIEWS_H

#include <datamunge/nn/host_storage.h>

DATAMUNGE_C_BEGIN

/** @brief Calculate a sliding window's shape and strides without allocating storage.
 *  @param shape Borrowed dimensions, one per axis.
 *  @param strides Borrowed element strides, one per axis.
 *  @param rank Number of input axes.
 *  @param axis Nonnegative axis to window.
 *  @param size Elements per window, from one to shape[axis].
 *  @param step Positive distance between window starts.
 *  @param out_shape Independent output with rank + 1 entries.
 *  @param out_strides Independent output with rank + 1 entries.
 *  @return DATAMUNGE_OK or an argument or stride overflow error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_window_layout(
    const int64_t* shape, const int64_t* strides, size_t rank, size_t axis, int64_t size,
    int64_t step, int64_t* out_shape, int64_t* out_strides);

/** @brief Add the gradients of overlapping windows back into a packed input gradient.
 *  @param input Borrowed window gradients, with the shape returned by window_layout().
 *  @param source Layout of input including the trailing window axis.
 *  @param output Disjoint, initialized, packed gradient buffer to accumulate into.
 *  @param output_bytes Accessible bytes in output.
 *  @param dtype A datamunge_nn_DType code shared by input and output.
 *  @param shape Borrowed original input dimensions.
 *  @param rank Number of original axes.
 *  @param axis Nonnegative axis that was windowed.
 *  @param size Elements per window.
 *  @param step Distance between window starts.
 *  @return DATAMUNGE_OK or a dtype, layout or workspace error.
 *  @see datamunge_nn_window_layout() */
DATAMUNGE_C_API datamunge_status datamunge_nn_window_sum(
    const void* input, datamunge_nn_HostLayout source, void* output, size_t output_bytes,
    int dtype, const int64_t* shape, size_t rank, size_t axis, int64_t size, int64_t step);

DATAMUNGE_C_END
#endif
