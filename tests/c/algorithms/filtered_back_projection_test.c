/** @file filtered_back_projection_test.c
 *  @brief C tests for datamunge/algorithms/filtered_back_projection.h. */
#include <datamunge/algorithms/filtered_back_projection.h>
#include <datamunge/base/alloc.h>
#include <math.h>

#include "../check.h"

int main(void) {
  double* img = NULL;
  CHECK_OK(datamunge_algorithms_disk_phantom(5, 1, 2, &img));
  CHECK(img[12] == 2 && img[0] == 0 && img[7] == 2 && img[6] == 0);
  datamunge_free(img);
  CHECK_STATUS(datamunge_algorithms_disk_phantom(0, 1, 1, &img), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tomography image side must be positive");
  CHECK_STATUS(datamunge_algorithms_disk_phantom(1 << 30, 1, 1, &img), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_algorithms_disk_phantom(3, -1, 1, &img), DATAMUNGE_INVALID_ARGUMENT);

  double* ang = NULL;
  CHECK_OK(datamunge_algorithms_parallel_projection_angles(4, &ang));
  CHECK(ang[0] == 0);
  CHECK_NEAR(ang[2], acos(-1.0) / 2, 1e-15);
  CHECK_STATUS(datamunge_algorithms_parallel_projection_angles(0, &img), DATAMUNGE_INVALID_ARGUMENT);

  /* Single bright pixel at the center: every view puts its whole mass on the center detector. */
  double point[9] = {0, 0, 0, 0, 1, 0, 0, 0, 0};
  double* s = NULL;
  CHECK_OK(datamunge_algorithms_radon_transform(point, 9, 3, ang, 4, 3, &s));
  for (int v = 0; v < 4; ++v) {
    CHECK_NEAR(s[v * 3 + 1], 1, 1e-15);
    CHECK_NEAR(s[v * 3] + s[v * 3 + 2], 0, 1e-15);
  }
  CHECK_STATUS(datamunge_algorithms_radon_transform(point, 8, 3, ang, 4, 3, &img), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tomography pixel input must have N*N values");

  const double* rows[4] = {s, s + 3, s + 6, s + 9};
  size_t widths[4] = {3, 3, 3, 3};
  double* f = NULL;
  size_t width = 0;
  CHECK_OK(datamunge_algorithms_ram_lak_filter(rows, widths, 4, &f, &width));
  CHECK(width == 3);
  CHECK_NEAR(f[1], 0.25, 1e-15);
  CHECK_NEAR(f[0], -1.0 / (acos(-1.0) * acos(-1.0)), 1e-15);
  datamunge_free(f);

  double* bp = NULL;
  CHECK_OK(datamunge_algorithms_back_projection(rows, widths, 4, 3, ang, 4, 3, &bp));
  CHECK_NEAR(bp[4], acos(-1.0), 1e-12); /* pi/M * M */
  datamunge_free(bp);
  CHECK_OK(datamunge_algorithms_filtered_back_projection(rows, widths, 4, 3, ang, 4, 3, &bp));
  CHECK(bp[4] > bp[0]);
  datamunge_free(bp);

  widths[2] = 2;
  CHECK_STATUS(datamunge_algorithms_back_projection(rows, widths, 4, 3, ang, 4, 3, &bp), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tomography detector row width mismatch");
  CHECK_STATUS(datamunge_algorithms_back_projection(rows, widths, 3, 3, ang, 4, 3, &bp), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tomography view count mismatch");
  CHECK_OK(datamunge_algorithms_ram_lak_filter(NULL, NULL, 0, &f, &width));
  CHECK(f == NULL && width == 0);
  datamunge_free(s);
  datamunge_free(ang);
  return check_finish();
}
