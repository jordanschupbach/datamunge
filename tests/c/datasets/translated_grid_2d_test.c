#include <datamunge/datasets/translated_grid_2d.h>
#include <float.h>

#include "../check.h"

int main(void) {
  const double xy[] = {1, 2, 0, 4, 5, 0};
  const datamunge_cmat_f64 centres = {xy + 3, 2, 2, -3, 1};
  const double expected[] = {5, 4, 3, 4, 5, 7, 3, 7, 2, 1, 0, 1, 2, 4, 0, 4};
  datamunge_mat_f64 points = {0};
  CHECK_OK(datamunge_datasets_translated_grid_2d(centres, 2, 2, -2, 3, 1, -1, &points));
  CHECK(points.rows == 8 && points.cols == 2 && points.row_stride == 2 && points.col_stride == 1);
  CHECK(points.data && memcmp(points.data, expected, sizeof expected) == 0);
  datamunge_free(points.data);

  CHECK_OK(datamunge_datasets_translated_grid_2d(centres, 0, 1, 0, 0, 0, 0, &points));
  CHECK(!points.data && points.rows == 0 && points.cols == 2);
  CHECK_OK(datamunge_datasets_translated_grid_2d(
      datamunge_cmat_f64_of(NULL, 0, 0), SIZE_MAX, SIZE_MAX, 0, 0, 0, 0, &points));
  CHECK(!points.data && points.rows == 0 && points.cols == 2);

  CHECK_STATUS(datamunge_datasets_translated_grid_2d(
                   datamunge_cmat_f64_of(xy, 1, 1), 0, 0, 0, 0, 0, 0, &points),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_datasets_translated_grid_2d(centres, 0, 0, 0, 0, INFINITY, 0, &points),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_datasets_translated_grid_2d(centres, SIZE_MAX, 2, 0, 0, 0, 0, &points),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_datasets_translated_grid_2d(
                   centres, SIZE_MAX / (2 * sizeof(double)), 2, 0, 0, 0, 0, &points),
               DATAMUNGE_LENGTH_ERROR);
  const double huge[] = {DBL_MAX, 0};
  CHECK_STATUS(datamunge_datasets_translated_grid_2d(
                   datamunge_cmat_f64_of(huge, 1, 2), 2, 1, DBL_MAX, 0, 0, 0, &points),
               DATAMUNGE_OVERFLOW);
  CHECK(!points.data && points.rows == 0 && points.cols == 2);
  return check_finish();
}
