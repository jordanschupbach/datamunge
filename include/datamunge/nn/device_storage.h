/** @file device_storage.h
 *  @brief Tensor byte storage, including native GPU packing and fill. */
#ifndef DATAMUNGE_NN_DEVICE_STORAGE_H
#define DATAMUNGE_NN_DEVICE_STORAGE_H

#include <datamunge/compute/context.h>

DATAMUNGE_C_BEGIN

/** @brief Allocate tensor storage on the supplied context.
 *  The allocation retains its context. GPU allocations are padded to a multiple of four bytes.
 *  @param context Borrowed compute context.
 *  @param bytes Logical size in bytes before padding.
 *  @param out Owned buffer, released with datamunge_compute_Buffer_release().
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR for a GPU size above UINT32_MAX - 3,
 *          or an argument or allocation error.
 *  @par Example
 *  @code
 *  datamunge_compute_Context* cpu;
 *  datamunge_compute_Context_create((datamunge_compute_Device){DATAMUNGE_COMPUTE_CPU, 0}, 1, &cpu);
 *  datamunge_compute_Buffer data;
 *  datamunge_nn_storage_allocate(cpu, 15, &data);
 *  datamunge_compute_Buffer_release(&data);
 *  datamunge_compute_Context_release(cpu);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_storage_allocate(
    datamunge_compute_Context* context, size_t bytes, datamunge_compute_Buffer* out);

/** @brief Transfer a packed byte range between tensor storage buffers.
 *  @param source_context Borrowed context owning source.
 *  @param source Borrowed packed source buffer.
 *  @param offset Starting byte relative to source.
 *  @param target_context Borrowed context owning target.
 *  @param target Borrowed packed destination.
 *  @param bytes Logical byte count to transfer, excluding device padding.
 *  @return DATAMUNGE_OK or an argument, range, allocation or compute error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_storage_transfer(
    datamunge_compute_Context* source_context, datamunge_compute_Buffer source, size_t offset,
    datamunge_compute_Context* target_context, datamunge_compute_Buffer target, size_t bytes);

/** @brief Compile the packing and fill program for a GPU context.
 *  @param context Borrowed GPU context.
 *  @param out Native program, released with datamunge_compute_Program_release().
 *  @return DATAMUNGE_OK or a compute compilation or argument error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_storage_program(
    datamunge_compute_Context* context, datamunge_compute_Program** out);

/** @brief Pack a strided GPU view without converting element bits.
 *  @param context Borrowed GPU context owning the buffers and program.
 *  @param program Program obtained from datamunge_nn_storage_program().
 *  @param input Borrowed, word-padded source buffer including all referenced elements.
 *  @param output Disjoint borrowed, word-padded destination.
 *  @param bytes Logical destination byte count, equal to width times the shape product.
 *  @param width Element width in bytes, one, four or eight.
 *  @param rank Number of axes.
 *  @param shape Borrowed axis lengths.
 *  @param strides Borrowed signed increments in elements.
 *  @param offset Element index of the first logical entry relative to input.
 *  @return DATAMUNGE_OK or a layout, allocation, or compute submission error.
 *  @see datamunge_nn_storage_fill() */
DATAMUNGE_C_API datamunge_status datamunge_nn_storage_pack(
    datamunge_compute_Context* context, const datamunge_compute_Program* program,
    datamunge_compute_Buffer input, datamunge_compute_Buffer output, size_t bytes,
    size_t width, size_t rank, const int64_t* shape, const int64_t* strides, int64_t offset);

/** @brief Fill a word-padded GPU buffer with a repeated scalar bit pattern.
 *  @param context Borrowed GPU context owning the output and program.
 *  @param program Program obtained from datamunge_nn_storage_program().
 *  @param output Borrowed destination.
 *  @param bytes Logical byte count, a multiple of width.
 *  @param pattern Borrowed little-endian scalar bytes.
 *  @param width Pattern width in bytes, one, four or eight.
 *  @return DATAMUNGE_OK or a layout or compute submission error.
 *  @see datamunge_nn_storage_pack() */
DATAMUNGE_C_API datamunge_status datamunge_nn_storage_fill(
    datamunge_compute_Context* context, const datamunge_compute_Program* program,
    datamunge_compute_Buffer output, size_t bytes, const void* pattern, size_t width);

DATAMUNGE_C_END
#endif
