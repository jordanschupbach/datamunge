/** @file convert.h
 *  @brief Copies between CPU NN storage and the general linear algebra tensor type. */
#ifndef DATAMUNGE_NN_CONVERT_H
#define DATAMUNGE_NN_CONVERT_H

#include <datamunge/linalg/tensor.h>
#include <datamunge/nn/host_storage.h>

DATAMUNGE_C_BEGIN

/** @brief Get the signed shape and dtype required to copy a numeric linear algebra tensor.
 *  @param input Borrowed linear algebra tensor.
 *  @param shape Caller-owned array of rank entries, or null for a scalar.
 *  @param rank Number of entries in shape; must match input rank.
 *  @param dtype Receives a datamunge_nn_DType code.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for string input or bad buffers,
 *          or DATAMUNGE_OVERFLOW for a dimension outside the signed range. */
DATAMUNGE_C_API datamunge_status datamunge_nn_from_linalg_shape(
    const datamunge_linalg_Tensor* input, int64_t* shape, size_t rank, int* dtype);

/** @brief Copy numeric linear algebra tensor elements to packed CPU storage.
 *  @param input Borrowed linear algebra tensor.
 *  @param output Disjoint caller-owned storage for input's dtype.
 *  @param output_bytes Number of accessible destination bytes.
 *  @return DATAMUNGE_OK or an argument or extent error.
 *  @see datamunge_nn_from_linalg_shape() */
DATAMUNGE_C_API datamunge_status datamunge_nn_from_linalg_copy(
    const datamunge_linalg_Tensor* input, void* output, size_t output_bytes);

/** @brief Create a linear algebra tensor by copying a CPU NN view.
 *  @param input Borrowed CPU tensor elements. Boolean input bytes are 0 or 1.
 *  @param layout Element strides, byte capacity and offset relative to input.
 *  @param dtype A datamunge_nn_DType code. Bool stays Bool and other types become Float64.
 *  @param shape Nonnegative dimensions. Null is allowed for rank zero.
 *  @param rank Number of axes.
 *  @param out Receives an owned tensor or null on failure. Release it with
 *             datamunge_linalg_Tensor_free().
 *  @return DATAMUNGE_OK or a dtype, extent, workspace or scheduler error.
 *  @par Example
 *  @code
 *  const int64_t shape[] = {2};
 *  const float values[] = {3.5f, 4.0f};
 *  datamunge_linalg_Tensor* result;
 *  datamunge_nn_to_linalg(values, (datamunge_nn_HostLayout){sizeof values, NULL, 0},
 *                       DATAMUNGE_NN_FLOAT32, shape, 1, &result);
 *  datamunge_linalg_Tensor_free(result);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_to_linalg(
    const void* input, datamunge_nn_HostLayout layout, int dtype, const int64_t* shape,
    size_t rank, datamunge_linalg_Tensor** out);

DATAMUNGE_C_END
#endif
