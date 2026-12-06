/** @file io_impl.h
 *  @brief Reusable native tensor payload packing for numerical document encoders. */
#ifndef DATAMUNGE_NN_IO_IMPL_H
#define DATAMUNGE_NN_IO_IMPL_H

#include <datamunge/nn/tensor.h>

/** @brief Pack a validated nonempty host view and write the selected byte order.
 *  The byte offset points to the first element when packed is true. The caller
 *  verifies that output has the full payload size and does not alias storage. */
datamunge_status datamunge_nn_io_pack_payload(
    const void*               storage,
    datamunge_nn_TensorLayout layout,
    size_t                    start,
    bool                      packed,
    uint8_t*                  output,
    size_t                    bytes,
    size_t                    width,
    bool                      big_endian);

#endif
