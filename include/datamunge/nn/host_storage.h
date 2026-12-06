/** @file host_storage.h
 *  @brief Bit-preserving copies and fills of CPU tensor views. */
#ifndef DATAMUNGE_NN_HOST_STORAGE_H
#define DATAMUNGE_NN_HOST_STORAGE_H

#include <datamunge/base/status.h>
#include <datamunge/nn/dtype.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief A tensor layout inside a borrowed host byte buffer. */
typedef struct datamunge_nn_HostLayout {
  size_t bytes;           /**< Accessible buffer bytes. */
  const int64_t* strides; /**< One signed element stride per axis, or null for packed row-major. */
  int64_t offset;         /**< Index in elements relative to the supplied buffer. */
} datamunge_nn_HostLayout;

/** @brief Pack a CPU view into independent, row-major storage.
 *  @param input Borrowed input bytes.
 *  @param source Layout inside input.
 *  @param output Borrowed destination that does not overlap the byte interval enclosing the viewed input.
 *  @param output_bytes Accessible bytes starting at output.
 *  @param width Element size in bytes, one, four or eight.
 *  @param shape Borrowed nonnegative axis sizes.
 *  @param rank Number of axes, zero for a scalar.
 *  @return DATAMUNGE_OK or a layout, workspace or scheduler error.
 *  @par Example
 *  @code
 *  const int32_t input[] = {2, 4, 6};
 *  const int64_t shape[] = {3}, stride[] = {-1};
 *  int32_t output[3];
 *  datamunge_nn_host_pack(input, (datamunge_nn_HostLayout){sizeof input, stride, 2},
 *                        output, sizeof output, sizeof(int32_t), shape, 1); // {6, 4, 2}
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_host_pack(
    const void* input, datamunge_nn_HostLayout source, void* output, size_t output_bytes,
    size_t width, const int64_t* shape, size_t rank);

/** @brief Convert a CPU view to a different dtype in independent packed storage.
 *  Boolean outputs test whether the input is nonzero. Integer narrowing keeps
 *  the low bits. Float-to-integer conversion truncates toward zero and returns
 *  the destination minimum for NaN, infinity, or an out-of-range result.
 *  @param input Borrowed source bytes.
 *  @param source Layout inside input.
 *  @param input_dtype Source datamunge_nn_DType code.
 *  @param output Borrowed destination disjoint from the enclosing source byte interval.
 *  @param output_bytes Accessible destination bytes.
 *  @param output_dtype Destination datamunge_nn_DType code.
 *  @param shape Borrowed nonnegative axis lengths.
 *  @param rank Number of axes, zero for a scalar.
 *  @return DATAMUNGE_OK or a dtype, layout, workspace or scheduler error.
 *  @par Example
 *  @code
 *  const float values[] = {-2.75f, 3.5f};
 *  const int64_t shape[] = {2};
 *  int32_t out[2];
 *  datamunge_nn_host_cast(values, (datamunge_nn_HostLayout){sizeof values, NULL, 0}, DATAMUNGE_NN_FLOAT32,
 *                        out, sizeof out, DATAMUNGE_NN_INT32, shape, 1); // {-2, 3}
 *  @endcode
 *  @see datamunge_nn_host_pack() */
DATAMUNGE_C_API datamunge_status datamunge_nn_host_cast(
    const void* input, datamunge_nn_HostLayout source, int input_dtype,
    void* output, size_t output_bytes, int output_dtype, const int64_t* shape, size_t rank);

/** @brief Read one CPU element as a double, using the same conversion as host_cast.
 *  @param input Borrowed pointer to one element.
 *  @param dtype Source datamunge_nn_DType code.
 *  @param out Converted element; large integers may round.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @see datamunge_nn_host_cast() */
DATAMUNGE_C_API datamunge_status datamunge_nn_host_read_f64(const void* input, int dtype, double* out);

/** @brief Copy matching strided CPU views in logical row-major order.
 *  @param input Borrowed source bytes.
 *  @param source Source layout.
 *  @param output Borrowed destination that does not overlap the byte interval enclosing the viewed input.
 *  @param target Destination layout. Repeated addresses retain the last element assigned.
 *  @param width Element size in bytes, one, four or eight.
 *  @param shape Borrowed nonnegative axis sizes shared by the source and destination.
 *  @param rank Number of axes, zero for a scalar.
 *  @return DATAMUNGE_OK or a layout or workspace error.
 *  @see datamunge_nn_host_pack() */
DATAMUNGE_C_API datamunge_status datamunge_nn_host_copy(
    const void* input, datamunge_nn_HostLayout source, void* output, datamunge_nn_HostLayout target,
    size_t width, const int64_t* shape, size_t rank);

/** @brief Copy a broadcastable CPU view by snapshotting the source before any destination write.
 *  @param input Borrowed source bytes, which may alias output.
 *  @param source Layout inside input.
 *  @param source_shape Nonnegative source axis sizes.
 *  @param source_rank Number of source axes.
 *  @param output Borrowed destination.
 *  @param target Layout inside output. Repeated addresses retain the last element assigned.
 *  @param target_shape Nonnegative destination axis sizes.
 *  @param target_rank Number of destination axes.
 *  @param width Element size in bytes, one, four or eight.
 *  @return DATAMUNGE_OK or an argument, range or allocation error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_host_copy_snapshot(
    const void* input, datamunge_nn_HostLayout source, const int64_t* source_shape, size_t source_rank,
    void* output, datamunge_nn_HostLayout target, const int64_t* target_shape, size_t target_rank, size_t width);

/** @brief Fill a CPU view with a repeated scalar bit pattern.
 *  @param output Borrowed destination.
 *  @param target Layout inside output.
 *  @param pattern Borrowed width-byte scalar representation, captured before writing.
 *  @param width Element size in bytes, one, four or eight.
 *  @param shape Borrowed nonnegative axis sizes.
 *  @param rank Number of axes, zero for a scalar.
 *  @return DATAMUNGE_OK or a layout or workspace error.
 *  @see datamunge_nn_host_copy() */
DATAMUNGE_C_API datamunge_status datamunge_nn_host_fill(
    void* output, datamunge_nn_HostLayout target, const void* pattern, size_t width,
    const int64_t* shape, size_t rank);

/** @brief Compute the enclosing byte interval occupied by a valid tensor view.
 *  @param layout Borrowed buffer size, strides and element offset.
 *  @param width Bytes per element.
 *  @param shape Borrowed dimensions.
 *  @param rank Number of axes.
 *  @param begin Receives the offset of the first byte relative to the buffer, or zero for an empty view.
 *  @param end Receives the offset just past the last byte, or zero for an empty view.
 *  @return DATAMUNGE_OK or a shape or extent error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_view_interval(
    datamunge_nn_HostLayout layout, size_t width, const int64_t* shape, size_t rank,
    size_t* begin, size_t* end);

/** @brief Add matching strided CPU views in logical row-major order.
 *  Boolean accumulation uses OR and signed integer accumulation wraps at the storage width.
 *  @param input Borrowed source bytes.
 *  @param source Source layout.
 *  @param output Borrowed destination disjoint from the enclosing source interval.
 *  @param target Destination layout.
 *  @param dtype A datamunge_nn_DType code shared by the views.
 *  @param shape Borrowed nonnegative axis sizes.
 *  @param rank Number of axes, zero for a scalar.
 *  @return DATAMUNGE_OK or a layout or workspace error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_host_accumulate(
    const void* input, datamunge_nn_HostLayout source, void* output, datamunge_nn_HostLayout target,
    int dtype, const int64_t* shape, size_t rank);

DATAMUNGE_C_END
#endif
