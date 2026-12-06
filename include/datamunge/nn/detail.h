/** @file detail.h
 *  @brief Layout helpers used by native tensor kernel adapters. */
#ifndef DATAMUNGE_NN_DETAIL_H
#define DATAMUNGE_NN_DETAIL_H

#include <datamunge/base/export.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Find the common pitch of a tensor's contiguous innermost rows.
 *
 *  A rank-one tensor with unit stride returns its length. For higher ranks,
 *  each leading dimension must continue the same row sequence, and the
 *  pitch must be at least the innermost extent. Extents and strides are in
 *  elements. Empty extents follow the same stride relationships.
 *  @param shape Borrowed array of rank nonnegative extents.
 *  @param strides Borrowed array of rank signed strides.
 *  @param rank Number of axes.
 *  @return The row pitch, or -1 for a scalar, missing buffers, or a layout
 *  without a representable uniform pitch.
 *  @par Example
 *  @code{.c}
 *  const int64_t shape[] = {2, 3, 4}, strides[] = {24, 8, 1};
 *  int64_t pitch = datamunge_nn_uniform_row_stride(shape, strides, 3); // 8
 *  @endcode */
DATAMUNGE_C_API int64_t
datamunge_nn_uniform_row_stride(const int64_t* shape, const int64_t* strides, size_t rank);

DATAMUNGE_C_END
#endif
