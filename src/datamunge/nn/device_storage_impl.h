/** @file device_storage_impl.h
 *  @brief Shared native lifetime of an accounted tensor allocation. */
#ifndef DATAMUNGE_NN_DEVICE_STORAGE_IMPL_H
#define DATAMUNGE_NN_DEVICE_STORAGE_IMPL_H

#include <datamunge/compute/context.h>

DATAMUNGE_C_BEGIN

/** @brief A logical NN memory charge and its optional owned compute reference. */
typedef struct datamunge_nn_StorageOwner {
  datamunge_compute_Buffer buffer;
  int64_t bytes;
  bool charged;
} datamunge_nn_StorageOwner;

/** @brief Charge a zero-initialized owner whose surrounding handle owns the buffer.
 *  The caller retains the allocation until after releasing the charge. */
void datamunge_nn_storage_owner_charge(int64_t bytes, datamunge_nn_StorageOwner* out);

/** @brief Take one buffer reference and charge its nonnegative logical byte count.
 *  The caller supplies a nonempty allocation handle and a zero-initialized owner. */
void datamunge_nn_storage_owner_take(
    datamunge_compute_Buffer buffer, int64_t bytes, datamunge_nn_StorageOwner* out);

/** @brief Release the reference and its accounting, or do nothing for an empty owner. */
void datamunge_nn_storage_owner_release(datamunge_nn_StorageOwner* owner);

DATAMUNGE_C_END
#endif
