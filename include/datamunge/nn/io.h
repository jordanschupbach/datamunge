/** @file io.h
 *  @brief NumPy NPY and NPZ serialization over caller-owned storage.
 *  C++: io.hpp. */
#ifndef DATAMUNGE_NN_IO_H
#define DATAMUNGE_NN_IO_H

#include <datamunge/nn/binary.h>
#include <datamunge/nn/tensor.h>

DATAMUNGE_C_BEGIN

/** @brief One named host tensor to write into an archive.
 *  @see datamunge_nn_encode_npz() */
typedef struct datamunge_nn_NpyArray {
  datamunge_text name;             /**< Member name before adding the .npy suffix. */
  const void* storage;             /**< Borrowed host storage. */
  datamunge_nn_TensorLayout layout; /**< Tensor geometry inside storage. */
} datamunge_nn_NpyArray;

/** @brief Supply disjoint packed host storage for a decoded tensor.
 *  @param user Caller-owned context.
 *  @param name Member name without the .npy suffix, empty for a standalone NPY.
 *  @param shape Borrowed logical dimensions, valid during the callback.
 *  @param rank Number of dimensions.
 *  @param dtype Native element type after any widening.
 *  @param bytes Required writable bytes.
 *  @param output Receives the storage, which must remain valid until the member is decoded.
 *  @return DATAMUNGE_OK or a status that stops decoding. */
typedef datamunge_status (*datamunge_nn_NpyDestination)(
    void* user, datamunge_text name, const int64_t* shape, size_t rank,
    datamunge_nn_DType dtype, size_t bytes, uint8_t** output);

/** @brief Encode a host view as a little-endian, row-major NPY version-one document.
 *  @param storage Borrowed host storage. May be NULL for an empty tensor.
 *  @param layout Shape and signed strides in storage. A null stride array means packed.
 *  @param buffer Callback providing output disjoint from storage.
 *  @param user Borrowed callback context.
 *  @return DATAMUNGE_OK or a format, layout, allocation or callback error.
 *  @see io.hpp for a C++ round-trip example. */
DATAMUNGE_C_API datamunge_status datamunge_nn_encode_npy(
    const void* storage, datamunge_nn_TensorLayout layout, datamunge_nn_BinaryBuffer buffer, void* user);

/** @brief Decode NPY version one, two or three into host storage.
 *  Supports little- and big-endian C- and Fortran-order arrays. Signed and
 *  unsigned narrow integers widen to the matching native integer type.
 *  @param data Borrowed document.
 *  @param size Number of document bytes.
 *  @param destination Function supplying disjoint packed output.
 *  @param user Borrowed callback context.
 *  @return DATAMUNGE_OK or a format, extent, allocation or callback error.
 *  @see io.hpp for a C++ round-trip example. */
DATAMUNGE_C_API datamunge_status datamunge_nn_decode_npy(
    const uint8_t* data, size_t size, datamunge_nn_NpyDestination destination, void* user);

/** @brief Encode host arrays as uncompressed NPY members in input order.
 *  @param arrays Borrowed names, layouts and storage, valid until this call returns.
 *  @param count Number of members, at most 65535.
 *  @param buffer Callback providing output disjoint from the inputs.
 *  @param user Borrowed callback context.
 *  @return DATAMUNGE_OK or a format, layout, allocation or callback error.
 *  @see datamunge_nn_encode_npy() */
DATAMUNGE_C_API datamunge_status datamunge_nn_encode_npz(
    const datamunge_nn_NpyArray* arrays, size_t count, datamunge_nn_BinaryBuffer buffer, void* user);

/** @brief Decode NPZ members in archive order, including stored and DEFLATE members.
 *  Member names are passed to the callback as text and never opened as paths.
 *  @param data Borrowed archive.
 *  @param size Number of archive bytes.
 *  @param source Optional file name used in archive diagnostics.
 *  @param destination Function supplying disjoint packed output for each member.
 *  @param user Borrowed callback context.
 *  @return DATAMUNGE_OK or an archive, checksum, format, allocation or callback error.
 *  @see datamunge_nn_decode_npy() */
DATAMUNGE_C_API datamunge_status datamunge_nn_decode_npz(
    const uint8_t* data, size_t size, datamunge_text source, datamunge_nn_NpyDestination destination, void* user);

DATAMUNGE_C_END
#endif
