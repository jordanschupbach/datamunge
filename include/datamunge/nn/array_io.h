/** @file array_io.h
 *  @brief Explicit NPY layout, compressed NPZ archives and IDX encoding. C++: array_io.hpp. */
#ifndef DATAMUNGE_NN_ARRAY_IO_H
#define DATAMUNGE_NN_ARRAY_IO_H

#include <datamunge/nn/io.h>

DATAMUNGE_C_BEGIN

/** @brief Encode a signed-stride host view as a version-one NPY document.
 *  @param storage Borrowed CPU storage. May be null if there are no elements.
 *  @param layout View dimensions, dtype, offset, and strides in elements.
 *  @param fortran_order True for column-major order, false for row-major order.
 *  @param big_endian True for big-endian multibyte values. Bool has no byte order.
 *  @param buffer Callback providing final output storage disjoint from the input.
 *  @param user Borrowed callback context.
 *  @return DATAMUNGE_OK or a layout, format, extent, allocation or callback error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_encode_npy_ordered(storage, layout, true, true, output_bytes, context);
 *  @endcode
 *  @see datamunge_nn_decode_npy() */
DATAMUNGE_C_API datamunge_status datamunge_nn_encode_npy_ordered(
    const void*               storage,
    datamunge_nn_TensorLayout layout,
    bool                      fortran_order,
    bool                      big_endian,
    datamunge_nn_BinaryBuffer buffer,
    void*                     user);

/** @brief Validate the nonempty, unique names used by explicit NPZ encoding.
 *  Names are compared as byte strings and may contain slashes and embedded NUL bytes.
 *  @param arrays Borrowed descriptors. Only the name fields are read.
 *  @param count Number of names, possibly zero.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_validate_npz_names(arrays, count);
 *  @endcode
 *  @see datamunge_nn_encode_npz_with_compression() */
DATAMUNGE_C_API datamunge_status
datamunge_nn_validate_npz_names(const datamunge_nn_NpyArray* arrays, size_t count);

/** @brief Write ordered NPY members with ZIP32 records, checksums and optional DEFLATE.
 *  Names must be unique, nonempty and at most 65531 bytes before appending .npy.
 *  Compressed members use the deterministic native compressor at level six.
 *  @param arrays Borrowed member names and tensor views.
 *  @param count Number of members. A zero count produces a valid empty archive.
 *  @param compressed True for ZIP method 8, false for stored members.
 *  @param buffer Callback providing final archive storage disjoint from the inputs.
 *  @param user Borrowed callback context.
 *  @return DATAMUNGE_OK or a name, layout, compression, ZIP32, allocation or callback error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_encode_npz_with_compression(arrays, count, true, output_bytes, context);
 *  @endcode
 *  @see datamunge_nn_decode_npz() */
DATAMUNGE_C_API datamunge_status datamunge_nn_encode_npz_with_compression(
    const datamunge_nn_NpyArray* arrays,
    size_t                       count,
    bool                         compressed,
    datamunge_nn_BinaryBuffer    buffer,
    void*                        user);

/** @brief Encode a host tensor using a big-endian IDX header and payload.
 *  Supports Int32, Float32 and Float64. Byte mode accepts any native dtype if
 *  its values are finite integers from 0 through 255. Bool always uses byte mode.
 *  @param storage Borrowed CPU storage.
 *  @param layout View with rank 1 through 255 and positive UINT32 dimensions.
 *  @param unsigned_byte True to convert samples to unsigned bytes.
 *  @param buffer Callback providing disjoint writable storage. Invalid byte values
 *                may leave a prefix written and the returned status must be checked.
 *  @param user Borrowed callback context.
 *  @return DATAMUNGE_OK or a layout, value, extent, allocation or callback error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_encode_idx(storage, layout, true, output_bytes, context);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_encode_idx(
    const void*               storage,
    datamunge_nn_TensorLayout layout,
    bool                      unsigned_byte,
    datamunge_nn_BinaryBuffer buffer,
    void*                     user);

DATAMUNGE_C_END
#endif
