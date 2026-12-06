/** @file array_io.c
 *  @brief IDX geometry, header and payload encoding into caller-supplied storage. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/array_io.h>
#include <datamunge/nn/host_storage.h>

#include "dtype_impl.h"
#include "io_impl.h"
#include "shape_impl.h"

/** @brief Write one dimension as a big-endian UINT32. */
static void put_dimension(uint8_t* out, uint32_t value) {
  out[0] = (uint8_t)(value >> 24);
  out[1] = (uint8_t)(value >> 16);
  out[2] = (uint8_t)(value >> 8);
  out[3] = (uint8_t)value;
}

/** @brief Convert packed numeric samples to IDX bytes, preserving the valid range exactly. */
static datamunge_status
byte_samples(const uint8_t* source, size_t count, size_t width, int dtype, uint8_t* output) {
  if (dtype == DATAMUNGE_NN_BOOL) {
    for (size_t i = 0; i < count; ++i)
      output[i] = source[i] != 0;
    return DATAMUNGE_OK;
  }
  for (size_t i = 0; i < count; ++i) {
    const double value = datamunge_nn_dtype_read_f64_inline(source + i * width, dtype);
    if (!(value >= 0.0 && value <= 255.0) || value != (uint8_t)value)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "IDX byte values require integers in0..255");
    output[i] = (uint8_t)value;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_encode_idx(
    const void*               storage,
    datamunge_nn_TensorLayout layout,
    bool                      unsigned_byte,
    datamunge_nn_BinaryBuffer buffer,
    void*                     user) {
  if (layout.rank < 1 || layout.rank > 255)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "IDX requires rank1..255");
  unsigned_byte = unsigned_byte || layout.dtype == DATAMUNGE_NN_BOOL;
  unsigned int type;
  if (unsigned_byte)
    type = 8;
  else if (layout.dtype == DATAMUNGE_NN_INT32)
    type = 12;
  else if (layout.dtype == DATAMUNGE_NN_FLOAT32)
    type = 13;
  else if (layout.dtype == DATAMUNGE_NN_FLOAT64)
    type = 14;
  else
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unsupported IDX dtype");
  const size_t width = datamunge_nn_dtype_size_inline(layout.dtype);
  if (!width || !buffer || !layout.shape)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "IDX: missing layout, storage or output callback");

  for (size_t i = 0; i < layout.rank; ++i)
    if (layout.shape[i] <= 0 || (uint64_t)layout.shape[i] > UINT32_MAX)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "IDX dimensions require positive UINT32 values");
  if (!storage)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "IDX: missing input storage");
  int64_t count = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(layout.shape, layout.rank, &count));
  const size_t header = 4 + 4 * layout.rank, output_width = unsigned_byte ? 1 : width;
  if ((uint64_t)count > (SIZE_MAX - header) / output_width || (uint64_t)count > SIZE_MAX / width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "IDX: output extent overflow");

  const datamunge_nn_HostLayout source = {layout.storage_bytes, layout.strides, layout.offset};
  size_t                        first = 0, end = 0;
  DATAMUNGE_TRY(datamunge_nn_view_interval(source, width, layout.shape, layout.rank, &first, &end));
  const bool packed = !layout.strides || datamunge_nn_shape_is_contiguous_inline(
                                             layout.shape, layout.strides, layout.rank, false);
  uint8_t* out = NULL;
  DATAMUNGE_TRY(buffer(user, header + (size_t)count * output_width, &out));
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "IDX: missing output storage");

  out[0] = out[1] = 0;
  out[2]          = (uint8_t)type;
  out[3]          = (uint8_t)layout.rank;
  for (size_t i = 0; i < layout.rank; ++i)
    put_dimension(out + 4 + i * 4, (uint32_t)layout.shape[i]);

  const size_t bytes = (size_t)count * width;
  if (!unsigned_byte)
    return datamunge_nn_io_pack_payload(
        storage, layout, first, packed, out + header, bytes, width, true);
  if (packed)
    return byte_samples(
        (const uint8_t*)storage + first, (size_t)count, width, layout.dtype, out + header);

  uint8_t* work = datamunge_alloc(bytes);
  if (!work)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "IDX: sample packing workspace");
  datamunge_status status =
      datamunge_nn_host_pack(storage, source, work, bytes, width, layout.shape, layout.rank);
  if (status == DATAMUNGE_OK)
    status = byte_samples(work, (size_t)count, width, layout.dtype, out + header);
  datamunge_free(work);
  return status;
}
