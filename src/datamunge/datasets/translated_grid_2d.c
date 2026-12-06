/** @file translated_grid_2d.c
 *  @brief Deterministic translated rectangular grids. */
#include <datamunge/datasets/translated_grid_2d.h>

#include <math.h>
#include <stdint.h>

datamunge_status datamunge_datasets_translated_grid_2d(
    datamunge_cmat_f64 centres, size_t columns, size_t rows,
    double x_step, double y_step, double x_offset, double y_offset,
    datamunge_mat_f64* out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "translated_grid_2d: null output");
  if (!isfinite(x_step) || !isfinite(y_step) || !isfinite(x_offset) || !isfinite(y_offset))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "translated_grid_2d: nonfinite spacing/offset");
  if (centres.rows && (centres.cols != 2 || !centres.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "translated_grid_2d: invalid centre");
  for (size_t i = 0; i < centres.rows; ++i) {
    if (!isfinite(datamunge_cmat_f64_get(centres, i, 0)) ||
        !isfinite(datamunge_cmat_f64_get(centres, i, 1)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "translated_grid_2d: invalid centre");
  }
  if (!centres.rows || !columns || !rows) {
    *out = datamunge_mat_f64_of(NULL, 0, 2);
    return DATAMUNGE_OK;
  }
  const size_t point_capacity = SIZE_MAX / (2 * sizeof(double));
  if (centres.rows > point_capacity / columns / rows)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "translated_grid_2d: point count overflow");
  const size_t count = centres.rows * rows * columns;
  double* data = datamunge_alloc(count * 2 * sizeof *data);
  if (!data)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "translated_grid_2d: cannot allocate points");
  double* point = data;
  for (size_t i = 0; i < centres.rows; ++i) {
    const double cx = datamunge_cmat_f64_get(centres, i, 0);
    const double cy = datamunge_cmat_f64_get(centres, i, 1);
    for (size_t row = 0; row < rows; ++row) {
      for (size_t col = 0; col < columns; ++col) {
        const double x = cx + x_step * (double)col + x_offset;
        const double y = cy + y_step * (double)row + y_offset;
        if (!isfinite(x) || !isfinite(y)) {
          datamunge_free(data);
          return datamunge_error(DATAMUNGE_OVERFLOW, "translated_grid_2d: nonfinite coordinate");
        }
        *point++ = x;
        *point++ = y;
      }
    }
  }
  *out = datamunge_mat_f64_of(data, count, 2);
  return DATAMUNGE_OK;
}
