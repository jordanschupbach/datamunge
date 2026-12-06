/** @file index.h
 *  @brief Packed CPU gathering, indexed accumulation, and coordinate conversion. */
#ifndef DATAMUNGE_NN_INDEX_H
#define DATAMUNGE_NN_INDEX_H

#include <datamunge/base/status.h>
#include <datamunge/nn/dtype.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Resolve signed indices or mark ignored indices with -1.
 *  @param indices Input of count signed positions. May equal out.
 *  @param out Resolved positions, with count entries.
 *  @param count Number of positions.
 *  @param extent Axis size.
 *  @param drop If true, everything outside [0, extent) is ignored.
 *              Otherwise negative positions wrap and invalid indices return OUT_OF_RANGE.
 *  @param operation Name prefixed to diagnostic messages.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_nn_resolve_indices(
    const int64_t* indices, int64_t* out, size_t count, int64_t extent, bool drop, const char* operation);

/** @brief Copy blocks from [outer, extent, inner] to [outer, count, inner].
 *  @param input Disjoint input with outer times extent times inner elements.
 *  @param output Output with outer times count times inner elements.
 *  @param outer Leading block count.
 *  @param extent Indexed axis size.
 *  @param inner Contiguous values per selected position.
 *  @param indices Count resolved positions. A position of -1 produces zeros.
 *  @param count Number of positions.
 *  @param width Element size in bytes, one, four or eight.
 *  @return DATAMUNGE_OK or an argument, bounds or overflow error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_gather_blocks(
    const void* input, void* output, size_t outer, size_t extent, size_t inner,
    const int64_t* indices, size_t count, size_t width);

/** @brief Accumulate blocks from [outer, count, inner] into [outer, extent, inner].
 *  @param input Disjoint input with outer times count times inner elements.
 *  @param output Initialized output with outer times extent times inner elements.
 *  @param outer Leading block count.
 *  @param extent Indexed axis size.
 *  @param inner Contiguous values per selected position.
 *  @param indices Count resolved positions. A position of -1 is ignored.
 *  @param count Number of positions; duplicates accumulate in input order.
 *  @param dtype A datamunge_nn_DType code. Boolean accumulation uses OR.
 *  @return DATAMUNGE_OK or an argument, bounds or overflow error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_scatter_blocks(
    const void* input, void* output, size_t outer, size_t extent, size_t inner,
    const int64_t* indices, size_t count, int dtype);

/** @brief Flatten nonnegative coordinates over the first depth axes in row-major order.
 *  @param indices Borrowed rows times depth coordinate entries.
 *  @param shape Borrowed depth axis sizes.
 *  @param rows Number of coordinate tuples.
 *  @param depth Number of axes per tuple. Zero produces rows zeros.
 *  @param out Caller-owned rows result entries.
 *  @param operation Name prefixed to diagnostic messages.
 *  @return DATAMUNGE_OK or an argument, bounds or overflow error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_flatten_indices(
    const int64_t* indices, const int64_t* shape, size_t rows, size_t depth, int64_t* out, const char* operation);

/** @brief Place a scalar in the selected column of each initialized output row.
 *  @param indices Borrowed count signed positions; values outside [0, depth) are ignored.
 *  @param count Number of output rows.
 *  @param depth Number of elements per row.
 *  @param value Scalar converted to dtype.
 *  @param dtype Destination datamunge_nn_DType code.
 *  @param output Initialized buffer of count times depth elements.
 *  @return DATAMUNGE_OK or an argument, bounds or overflow error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_write_one_hot(
    const int64_t* indices, size_t count, size_t depth, double value, int dtype, void* output);

/** @brief Find the first keep positions of each row in stable sorted order.
 *  @param input Borrowed packed rows, disjoint from output.
 *  @param rows Number of rows.
 *  @param width Number of elements per row.
 *  @param keep Number of positions to return per row, at most width.
 *  @param dtype A datamunge_nn_DType code.
 *  @param descending True for descending numeric order. NaNs follow the numeric values.
 *  @param out Caller-owned rows times keep positions. Ties retain input order.
 *  @return DATAMUNGE_OK or an argument, extent or allocation error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_sort_indices(
    const void* input, size_t rows, size_t width, size_t keep, int dtype, bool descending, int64_t* out);

/** @brief Convert row-local positions to flat positions in the original matrix.
 *  @param indices Borrowed rows times keep local positions. May equal out.
 *  @param rows Original matrix rows.
 *  @param width Original matrix columns.
 *  @param keep Number of positions per row.
 *  @param out Caller-owned flat positions.
 *  @return DATAMUNGE_OK or an argument, bounds or overflow error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_rebase_indices(
    const int64_t* indices, size_t rows, size_t width, size_t keep, int64_t* out);

DATAMUNGE_C_END
#endif
