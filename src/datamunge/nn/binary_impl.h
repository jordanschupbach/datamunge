/** @file binary_impl.h
 *  @brief Private write-stage reporting for native file adapters. */
#ifndef DATAMUNGE_NN_BINARY_IMPL_H
#define DATAMUNGE_NN_BINARY_IMPL_H

#include <datamunge/nn/binary.h>

/** @brief A complete write or the stage that failed. */
typedef enum datamunge_nn_BinaryWriteStatus {
  DATAMUNGE_NN_BINARY_WRITTEN,
  DATAMUNGE_NN_BINARY_WRITE_INVALID,
  DATAMUNGE_NN_BINARY_WRITE_OPEN,
  DATAMUNGE_NN_BINARY_WRITE_DATA,
  DATAMUNGE_NN_BINARY_WRITE_CLOSE
} datamunge_nn_BinaryWriteStatus;

/** @brief Replace a file, distinguishing an unsuccessful open, write, or close. */
datamunge_nn_BinaryWriteStatus datamunge_nn_binary_write_status(
    const datamunge_nn_PathChar* path,
    const uint8_t*               data,
    size_t                       size);

#endif
