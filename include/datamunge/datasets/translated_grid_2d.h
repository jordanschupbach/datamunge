/** @file translated_grid_2d.h
 *  @brief Replicate a rectangular grid around each supplied two-dimensional centre. */
#ifndef DATAMUNGE_DATASETS_TRANSLATED_GRID_2D_H
#define DATAMUNGE_DATASETS_TRANSLATED_GRID_2D_H

#include <datamunge/base/alloc.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>

DATAMUNGE_C_BEGIN

/** @brief Generate a rectangular lattice around each centre.
 *
 *  Output rows are ordered by centre, grid row, then grid column. The coordinates
 *  are centre plus the corresponding step times the axis index, then plus the
 *  axis offset. Negative and zero steps are allowed.
 *
 *  @param centres Borrowed strided matrix of finite centres with two columns.
 *         Empty matrices are accepted regardless of column count.
 *  @param columns Number of grid columns per centre.
 *  @param rows Number of grid rows per centre.
 *  @param x_step Finite horizontal spacing.
 *  @param y_step Finite vertical spacing.
 *  @param x_offset Finite horizontal offset.
 *  @param y_offset Finite vertical offset.
 *  @param out Receives an owned, contiguous two-column matrix on success.
 *         Release its data with datamunge_free(). Empty inputs or a zero axis
 *         count produce an empty matrix after validation. Unchanged on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs,
 *         DATAMUNGE_LENGTH_ERROR for a size overflow, DATAMUNGE_NO_MEMORY if
 *         allocation fails, or DATAMUNGE_OVERFLOW for a nonfinite coordinate.
 *  @par Example
 *  @code
 *  const double centre[] = {1.0, 2.0};
 *  datamunge_mat_f64 points;
 *  if (datamunge_datasets_translated_grid_2d(
 *          datamunge_cmat_f64_of(centre, 1, 2), 2, 1, 3, 0, 0, 0, &points) == DATAMUNGE_OK) {
 *    // The two rows are (1, 2) and (4, 2).
 *    datamunge_free(points.data);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_datasets_translated_grid_2d(
    datamunge_cmat_f64 centres, size_t columns, size_t rows,
    double x_step, double y_step, double x_offset, double y_offset,
    datamunge_mat_f64* out);

DATAMUNGE_C_END
#endif
