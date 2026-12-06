/** @file tensor.h
 *  @brief Native tensor geometry and reference-counted views of compute buffers. */
#ifndef DATAMUNGE_NN_TENSOR_H
#define DATAMUNGE_NN_TENSOR_H

#include <datamunge/base/text.h>
#include <datamunge/compute/context.h>
#include <datamunge/nn/dtype.h>

DATAMUNGE_C_BEGIN

/** @brief A tensor handle with immutable geometry and retained mutable storage. */
typedef struct datamunge_nn_Tensor datamunge_nn_Tensor;

/** @brief Borrowed tensor metadata measured in elements except for storage_bytes. */
typedef struct datamunge_nn_TensorLayout {
  const int64_t* shape;    /**< One axis length per dimension. */
  const int64_t* strides;  /**< One signed stride per dimension. */
  size_t rank;             /**< Number of axes. Zero denotes a scalar. */
  int64_t offset;          /**< Absolute element offset in the storage. */
  size_t storage_bytes;    /**< Logical storage capacity, excluding device padding. */
  datamunge_nn_DType dtype; /**< Element representation. */
} datamunge_nn_TensorLayout;

/** @brief Compute the row-major strides and byte count for an allocation.
 *  @param shape Nonnegative axis lengths.
 *  @param rank Number of dimensions.
 *  @param dtype Element representation.
 *  @param strides Disjoint output of rank strides. May be partially written on error.
 *  @param bytes Receives the allocation size on success.
 *  @return DATAMUNGE_OK or an argument or extent error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_tensor_dense_layout(
    const int64_t* shape, size_t rank, int dtype, int64_t* strides, size_t* bytes);

/** @brief Locate a logical element in storage, accepting negative indices.
 *  @param layout Tensor metadata with strides in elements.
 *  @param index One index per axis.
 *  @param count Number of supplied indices, equal to rank.
 *  @param out Receives the byte offset from the storage origin on success.
 *  @return DATAMUNGE_OK or an argument, range or extent error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_tensor_byte_offset(
    datamunge_nn_TensorLayout layout, const int64_t* index, size_t count, size_t* out);

/** @brief Create a tensor with uninitialized row-major storage.
 *  @param context Borrowed allocation context, retained by the resulting storage.
 *  @param shape Axis lengths, copied by this call.
 *  @param rank Number of axes.
 *  @param dtype Element representation.
 *  @param out Receives one reference on success.
 *  @return DATAMUNGE_OK or an argument, extent or allocation error.
 *  @par Example
 *  @code
 *  datamunge_nn_Tensor* tensor = NULL;
 *  if (datamunge_nn_Tensor_empty(context, (int64_t[]){2, 3}, 2, DATAMUNGE_NN_FLOAT32, &tensor) == DATAMUNGE_OK) {
 *    datamunge_compute_fill(context, datamunge_nn_Tensor_buffer(tensor), 0);
 *    datamunge_nn_Tensor_release(tensor);
 *  }
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_Tensor_empty(
    datamunge_compute_Context* context, const int64_t* shape, size_t rank, int dtype,
    datamunge_nn_Tensor** out);

/** @brief Share a tensor's backing storage with independent geometry.
 *  @param source Borrowed tensor.
 *  @param shape Axis lengths, copied by this call.
 *  @param strides Signed element strides, copied by this call.
 *  @param rank Number of axes.
 *  @param offset Absolute element offset from the start of the backing storage.
 *  @param out Receives one reference on success.
 *  @return DATAMUNGE_OK or an argument, extent, allocation or storage range error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_Tensor_view(
    const datamunge_nn_Tensor* source, const int64_t* shape, const int64_t* strides,
    size_t rank, int64_t offset, datamunge_nn_Tensor** out);

/** @brief Add a reference to a live tensor. */
DATAMUNGE_C_API void datamunge_nn_Tensor_retain(datamunge_nn_Tensor* tensor);

/** @brief Drop one tensor reference. NULL is ignored. */
DATAMUNGE_C_API void datamunge_nn_Tensor_release(datamunge_nn_Tensor* tensor);

/** @brief Borrow layout and axis arrays until the tensor's final reference is released. */
DATAMUNGE_C_API datamunge_nn_TensorLayout datamunge_nn_Tensor_layout(const datamunge_nn_Tensor* tensor);

/** @brief Borrow the whole backing compute buffer until the tensor is released. */
DATAMUNGE_C_API datamunge_compute_Buffer datamunge_nn_Tensor_buffer(const datamunge_nn_Tensor* tensor);

/** @brief Return the mutation version shared by all views of a tensor's storage.
 *  Reads and writes to the storage require the caller's normal synchronization. */
DATAMUNGE_C_API uint64_t datamunge_nn_Tensor_version(const datamunge_nn_Tensor* tensor);

/** @brief Invalidate saved references after an external write through a borrowed buffer. */
DATAMUNGE_C_API void datamunge_nn_Tensor_mark_modified(datamunge_nn_Tensor* tensor);

/** @brief Fill a CPU tensor or strided view, advancing its version on success. */
DATAMUNGE_C_API datamunge_status datamunge_nn_Tensor_fill(datamunge_nn_Tensor* tensor, double value);

/** @brief Broadcast and copy CPU tensor values, converting to the target dtype if necessary.
 *  A shared source buffer is read before the first write. On success the target's shared
 *  storage version advances once. */
DATAMUNGE_C_API datamunge_status datamunge_nn_Tensor_copy(
    datamunge_nn_Tensor* target, const datamunge_nn_Tensor* source);

/** @brief Read a logical element of a CPU tensor as double.
 *  @param tensor Borrowed tensor.
 *  @param index One index per axis, accepting negative indices.
 *  @param count Number of supplied indices.
 *  @param out Receives the converted value on success.
 *  @return DATAMUNGE_OK or an index, extent, argument or device error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_Tensor_at(
    const datamunge_nn_Tensor* tensor, const int64_t* index, size_t count, double* out);

/** @brief Optional formatter for a floating point element in the rendered values.
 *  @param userdata State supplied by the caller.
 *  @param value The element as double.
 *  @param text The current rendering, to which the formatter appends.
 *  @return DATAMUNGE_OK or a status that stops rendering. */
typedef datamunge_status (*datamunge_nn_TensorFloatFormatter)(
    void* userdata, double value, datamunge_text_buffer* text);

/** @brief Render CPU tensor values as nested lists or a scalar.
 *  @param storage Borrowed host storage. May be null when the tensor has no elements.
 *  @param layout Borrowed shape and strides including the absolute element offset.
 *  @param max_elements Above this count, show the first and last three items of each long axis.
 *  @param format_float Optional floating point formatter. Null uses six significant digits
 *                      and the C-locale decimal separator.
 *  @param userdata State passed to the optional formatter.
 *  @param out Receives NUL-terminated text, released with datamunge_free().
 *  @param length Optional output byte count, excluding the terminating NUL.
 *  @return DATAMUNGE_OK or a layout, allocation or formatter error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_tensor_values_string(
    const void* storage, datamunge_nn_TensorLayout layout, int64_t max_elements,
    datamunge_nn_TensorFloatFormatter format_float, void* userdata, char** out, size_t* length);

/** @brief Compute the number of values in a half-open arithmetic range.
 *  @param start First value.
 *  @param stop Exclusive upper or lower bound.
 *  @param step Nonzero increment.
 *  @param out Receives the element count.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_nn_tensor_arange_count(
    double start, double stop, double step, int64_t* out);

/** @brief Fill packed storage with an arithmetic progression.
 *  @param output Packed host storage aligned for dtype.
 *  @param bytes Accessible bytes in output.
 *  @param dtype Element representation.
 *  @param count Number of values to write.
 *  @param start First value.
 *  @param step Increment between values.
 *  @return DATAMUNGE_OK or a dtype, argument or extent error.
 *  @see datamunge_nn_tensor_arange_count() */
DATAMUNGE_C_API datamunge_status datamunge_nn_tensor_write_arange(
    void* output, size_t bytes, int dtype, int64_t count, double start, double step);

/** @brief Fill packed storage with equally spaced values including the endpoints.
 *  @param output Packed host storage aligned for dtype.
 *  @param bytes Accessible bytes in output.
 *  @param dtype Element representation.
 *  @param count Number of values to write. A count of one writes start.
 *  @param start First endpoint.
 *  @param stop Last endpoint.
 *  @return DATAMUNGE_OK or a dtype, argument or extent error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_tensor_write_linspace(
    void* output, size_t bytes, int dtype, int64_t count, double start, double stop);

/** @brief Write the diagonal ones of an identity matrix in packed host storage.
 *  @param output Packed square matrix aligned for dtype and zero off the diagonal.
 *  @param bytes Accessible bytes in output.
 *  @param dtype Element representation.
 *  @param order Number of rows and columns.
 *  @return DATAMUNGE_OK or a dtype, argument or extent error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_tensor_write_eye_diagonal(
    void* output, size_t bytes, int dtype, int64_t order);

DATAMUNGE_C_END
#endif
