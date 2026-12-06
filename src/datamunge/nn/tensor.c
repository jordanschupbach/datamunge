/** @file tensor.c
 *  @brief Native tensor geometry and allocation ownership. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/device_storage.h>
#include <datamunge/nn/host_storage.h>
#include <datamunge/nn/tensor.h>

#include <math.h>
#include "../base/platform/atomic.h"
#include <string.h>

#include "dtype_impl.h"
#include "shape_impl.h"
#include "device_storage_impl.h"
#include "tensor_impl.h"

struct datamunge_nn_Tensor {
  atomic_size_t refs;
  struct datamunge_nn_Tensor* owner; /**< The original allocation owner, or self. */
  datamunge_nn_StorageOwner storage;
  uint64_t version; /**< Mutation version read and written through owner. */
  datamunge_nn_TensorLayout layout;
  int64_t axes[]; /**< Owned axis lengths followed by strides. */
};

datamunge_status datamunge_nn_tensor_dense_layout(
    const int64_t* shape, size_t rank, int dtype, int64_t* strides, size_t* bytes) {
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  if (!width)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unknown tensor dtype");
  if (!bytes || (rank && (!shape || !strides)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tensor: missing shape or layout output");
  int64_t count = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(shape, rank, &count));
  if ((uint64_t)count > SIZE_MAX / width || (uint64_t)count > INT64_MAX / width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "tensor byte count overflow");
  DATAMUNGE_TRY(datamunge_nn_contiguous_strides_inline(shape, rank, strides));
  *bytes = (size_t)count * width;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_tensor_byte_offset(
    datamunge_nn_TensorLayout layout, const int64_t* index, size_t count, size_t* out) {
  return datamunge_nn_tensor_byte_offset_inline(layout, index, count, out);
}

/** @brief Allocate one owner with contiguous storage for its immutable axes. */
static datamunge_status allocate_geometry(
    const int64_t* shape, size_t rank, int dtype, datamunge_nn_Tensor** out) {
  if (rank > (SIZE_MAX - sizeof(datamunge_nn_Tensor)) / (2 * sizeof(int64_t)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "tensor metadata size overflow");
  datamunge_nn_Tensor* tensor = datamunge_alloc(sizeof *tensor + 2 * rank * sizeof *shape);
  if (!tensor)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "tensor metadata allocation");
  atomic_init(&tensor->refs, 1);
  tensor->owner = tensor;
  tensor->storage = (datamunge_nn_StorageOwner){0};
  tensor->version = 0;
  tensor->layout = (datamunge_nn_TensorLayout){
      tensor->axes, tensor->axes + rank, rank, 0, 0, (datamunge_nn_DType)dtype};
  if (rank)
    memcpy(tensor->axes, shape, rank * sizeof *shape);
  *out = tensor;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_Tensor_empty(
    datamunge_compute_Context* context, const int64_t* shape, size_t rank, int dtype,
    datamunge_nn_Tensor** out) {
  if (!out || !context || (rank && !shape) || !datamunge_nn_dtype_size_inline(dtype))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tensor: invalid context, shape, dtype or output");
  datamunge_nn_Tensor* tensor = NULL;
  DATAMUNGE_TRY(allocate_geometry(shape, rank, dtype, &tensor));
  datamunge_status status = datamunge_nn_tensor_dense_layout(
      shape, rank, dtype, tensor->axes + rank, &tensor->layout.storage_bytes);
  datamunge_compute_Buffer buffer = {0};
  if (status == DATAMUNGE_OK)
    status = datamunge_nn_storage_allocate(context, tensor->layout.storage_bytes, &buffer);
  if (status != DATAMUNGE_OK) {
    datamunge_nn_Tensor_release(tensor);
    return status;
  }
  datamunge_nn_storage_owner_take(buffer, (int64_t)tensor->layout.storage_bytes, &tensor->storage);
  *out = tensor;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_Tensor_view(
    const datamunge_nn_Tensor* source, const int64_t* shape, const int64_t* strides,
    size_t rank, int64_t offset, datamunge_nn_Tensor** out) {
  if (!out || !source || (rank && (!shape || !strides)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tensor view: missing source or geometry");
  datamunge_nn_Tensor* tensor = NULL;
  DATAMUNGE_TRY(allocate_geometry(shape, rank, source->layout.dtype, &tensor));
  size_t begin = 0, end = 0;
  const datamunge_nn_HostLayout range = {source->layout.storage_bytes, strides, offset};
  const datamunge_status status = datamunge_nn_view_interval(range,
      datamunge_nn_dtype_size_inline(source->layout.dtype), shape, rank, &begin, &end);
  if (status != DATAMUNGE_OK) {
    datamunge_nn_Tensor_release(tensor);
    return status;
  }
  if (rank)
    memcpy(tensor->axes + rank, strides, rank * sizeof *strides);
  tensor->layout.offset = offset;
  tensor->layout.storage_bytes = source->layout.storage_bytes;
  tensor->owner = source->owner;
  datamunge_nn_Tensor_retain(tensor->owner);
  *out = tensor;
  return DATAMUNGE_OK;
}

void datamunge_nn_Tensor_retain(datamunge_nn_Tensor* tensor) {
  atomic_fetch_add_explicit(&tensor->refs, 1, memory_order_relaxed);
}

void datamunge_nn_Tensor_release(datamunge_nn_Tensor* tensor) {
  if (tensor && atomic_fetch_sub_explicit(&tensor->refs, 1, memory_order_acq_rel) == 1) {
    if (tensor->owner != tensor) {
      datamunge_nn_Tensor_release(tensor->owner);
    } else {
      datamunge_nn_storage_owner_release(&tensor->storage);
    }
    datamunge_free(tensor);
  }
}

datamunge_nn_TensorLayout datamunge_nn_Tensor_layout(const datamunge_nn_Tensor* tensor) {
  return tensor->layout;
}

datamunge_compute_Buffer datamunge_nn_Tensor_buffer(const datamunge_nn_Tensor* tensor) {
  return tensor->owner->storage.buffer;
}

datamunge_status datamunge_nn_Tensor_at(
    const datamunge_nn_Tensor* tensor, const int64_t* index, size_t count, double* out) {
  if (!tensor || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor::at: missing tensor or output");
  size_t offset = 0;
  DATAMUNGE_TRY(datamunge_nn_tensor_byte_offset_inline(tensor->layout, index, count, &offset));
  uint8_t* data = NULL;
  DATAMUNGE_TRY(datamunge_compute_Buffer_host_data(tensor->owner->storage.buffer, &data));
  *out = datamunge_nn_dtype_read_f64_inline(data + offset, tensor->layout.dtype);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_tensor_arange_count(
    double start, double stop, double step, int64_t* out) {
  if (step == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "arange: step must be nonzero");
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "arange: missing element count output");
  const double span = (stop - start) / step;
  const double count = span > 0 ? ceil(span) : 0;
  if (count >= 0x1p63)
    return datamunge_error(DATAMUNGE_OVERFLOW, "arange: element count overflow");
  *out = (int64_t)count;
  return DATAMUNGE_OK;
}

/** @brief Validate capacity for a packed factory before it writes any values. */
static datamunge_status check_factory(void* output, size_t bytes, int dtype, int64_t count) {
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  if (count < 0 || !width || (count && !output))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tensor factory: invalid count, dtype or output");
  if ((uint64_t)count > bytes / width)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "tensor factory: output buffer too small");
  return DATAMUNGE_OK;
}

/** @brief Instantiate the same packed write for each storage representation. */
#define FACTORY_CASE(CODE, T, CONVERT, BODY)                                                \
  case CODE: {                                                                              \
    T* data = output;                                                                       \
    BODY(CONVERT)                                                                           \
    break;                                                                                  \
  }

#define FACTORY_BOOL(x) ((uint8_t)((x) != 0))
#define FACTORY_F32(x) ((float)(x))
#define FACTORY_F64(x) (x)
#define FACTORY(BODY)                                                                       \
  switch (dtype) {                                                                          \
    FACTORY_CASE(DATAMUNGE_NN_BOOL, uint8_t, FACTORY_BOOL, BODY)                            \
    FACTORY_CASE(DATAMUNGE_NN_INT32, int32_t, datamunge_nn_i32_from_f64_inline, BODY)       \
    FACTORY_CASE(DATAMUNGE_NN_INT64, int64_t, datamunge_nn_i64_from_f64_inline, BODY)       \
    FACTORY_CASE(DATAMUNGE_NN_FLOAT32, float, FACTORY_F32, BODY)                            \
    FACTORY_CASE(DATAMUNGE_NN_FLOAT64, double, FACTORY_F64, BODY)                           \
  }

datamunge_status datamunge_nn_tensor_write_arange(
    void* output, size_t bytes, int dtype, int64_t count, double start, double step) {
  DATAMUNGE_TRY(check_factory(output, bytes, dtype, count));
#define ARANGE(CONVERT)                                                                     \
  for (int64_t i = 0; i < count; ++i)                                                       \
    data[i] = CONVERT(start + (double)i * step);
  FACTORY(ARANGE)
#undef ARANGE
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_tensor_write_linspace(
    void* output, size_t bytes, int dtype, int64_t count, double start, double stop) {
  DATAMUNGE_TRY(check_factory(output, bytes, dtype, count));
#define LINSPACE(CONVERT)                                                                   \
  for (int64_t i = 0; i < count; ++i)                                                       \
    data[i] = CONVERT(count == 1 ? start : start + (stop - start) * (double)i / (double)(count - 1));
  FACTORY(LINSPACE)
#undef LINSPACE
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_tensor_write_eye_diagonal(
    void* output, size_t bytes, int dtype, int64_t order) {
  if (order < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "eye: negative order");
  if (order && order > INT64_MAX / order)
    return datamunge_error(DATAMUNGE_OVERFLOW, "eye: element count overflow");
  DATAMUNGE_TRY(check_factory(output, bytes, dtype, order * order));
#define EYE(CONVERT)                                                                        \
  for (int64_t i = 0; i < order; ++i)                                                       \
    data[i * order + i] = CONVERT(1);
  FACTORY(EYE)
#undef EYE
  return DATAMUNGE_OK;
}

#undef FACTORY
#undef FACTORY_F64
#undef FACTORY_F32
#undef FACTORY_BOOL
#undef FACTORY_CASE

uint64_t datamunge_nn_Tensor_version(const datamunge_nn_Tensor* tensor) {
  return tensor->owner->version;
}

void datamunge_nn_Tensor_mark_modified(datamunge_nn_Tensor* tensor) {
  datamunge_nn_tensor_advance_version(&tensor->owner->version, 1);
}

datamunge_status datamunge_nn_Tensor_fill(datamunge_nn_Tensor* tensor, double value) {
  if (!tensor)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fill_: missing tensor");
  uint8_t* data = NULL;
  DATAMUNGE_TRY(datamunge_compute_Buffer_host_data(datamunge_nn_Tensor_buffer(tensor), &data));
  return datamunge_nn_tensor_fill_host(data, tensor->layout, value, &tensor->owner->version);
}

/** @brief Map the source's existing strides to the broadcast target rank. */
static datamunge_status copy_disjoint(
    void* target, datamunge_nn_TensorLayout t, const void* source, datamunge_nn_TensorLayout s, size_t width) {
  int64_t local[8] = {0};
  int64_t* strides = t.rank <= sizeof local / sizeof *local ? local : datamunge_calloc(t.rank, sizeof *strides);
  if (!strides)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "copy_: broadcast strides");
  const size_t leading = t.rank - s.rank;
  datamunge_status status = DATAMUNGE_OK;
  if (s.strides) {
    if (s.rank)
      memcpy(strides + leading, s.strides, s.rank * sizeof *strides);
  } else {
    status = datamunge_nn_contiguous_strides_inline(s.shape, s.rank, strides + leading);
  }
  if (status == DATAMUNGE_OK) {
    for (size_t i = 0; i < s.rank; ++i)
      if (s.shape[i] == 1)
        strides[leading + i] = 0;
    status = datamunge_nn_host_copy(source, (datamunge_nn_HostLayout){s.storage_bytes, strides, s.offset},
        target, (datamunge_nn_HostLayout){t.storage_bytes, t.strides, t.offset}, width, t.shape, t.rank);
  }
  if (strides != local)
    datamunge_free(strides);
  return status;
}

/** @brief Convert only the actual source elements before broadcasting the packed result. */
static datamunge_status copy_cast(
    void* target, datamunge_nn_TensorLayout t, const void* source, datamunge_nn_TensorLayout s, size_t width) {
  int64_t count = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(s.shape, s.rank, &count));
  if ((uint64_t)count > SIZE_MAX / width || (uint64_t)count > INT64_MAX / width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "copy_: cast byte count overflow");
  const size_t bytes = (size_t)count * width;
  void* packed = datamunge_alloc(bytes);
  if (!packed)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "copy_: cast allocation");
  datamunge_nn_StorageOwner charge = {0};
  datamunge_nn_storage_owner_charge((int64_t)bytes, &charge);
  const datamunge_nn_HostLayout input = {s.storage_bytes, s.strides, s.offset};
  datamunge_status status = datamunge_nn_host_cast(source, input, s.dtype, packed, bytes, t.dtype, s.shape, s.rank);
  if (status == DATAMUNGE_OK) {
    const datamunge_nn_TensorLayout dense = {s.shape, NULL, s.rank, 0, bytes, t.dtype};
    status = copy_disjoint(target, t, packed, dense, width);
  }
  datamunge_nn_storage_owner_release(&charge);
  datamunge_free(packed);
  return status;
}

datamunge_status datamunge_nn_tensor_copy_host(
    void* target, datamunge_nn_TensorLayout t, const void* source, datamunge_nn_TensorLayout s,
    bool aliases, uint64_t* version) {
  const size_t width = datamunge_nn_dtype_size_inline(t.dtype);
  if (!width || !datamunge_nn_dtype_size_inline(s.dtype))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "copy_: unknown dtype");
  if (!datamunge_nn_tensor_broadcasts_into(s.shape, s.rank, t.shape, t.rank))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "copy_: source does not broadcast to target");
  if (s.dtype != t.dtype) {
    DATAMUNGE_TRY(copy_cast(target, t, source, s, width));
  } else if (aliases) {
    DATAMUNGE_TRY(datamunge_nn_host_copy_snapshot(
        source, (datamunge_nn_HostLayout){s.storage_bytes, s.strides, s.offset}, s.shape, s.rank,
        target, (datamunge_nn_HostLayout){t.storage_bytes, t.strides, t.offset}, t.shape, t.rank, width));
  } else {
    DATAMUNGE_TRY(copy_disjoint(target, t, source, s, width));
  }
  datamunge_nn_tensor_advance_version(version, 1);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_Tensor_copy(datamunge_nn_Tensor* target, const datamunge_nn_Tensor* source) {
  if (!target || !source)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "copy_: missing source or target tensor");
  uint8_t* src = NULL;
  uint8_t* dst = NULL;
  DATAMUNGE_TRY(datamunge_compute_Buffer_host_data(datamunge_nn_Tensor_buffer(target), &dst));
  DATAMUNGE_TRY(datamunge_compute_Buffer_host_data(datamunge_nn_Tensor_buffer(source), &src));
  return datamunge_nn_tensor_copy_host(
      dst, target->layout, src, source->layout, target->owner == source->owner, &target->owner->version);
}
