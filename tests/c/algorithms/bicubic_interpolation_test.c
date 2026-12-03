/** @file bicubic_interpolation_test.c
 *  @brief C tests for datamunge/algorithms/bicubic_interpolation.h.
 */
#include "../check.h"

#include <datamunge/algorithms/bicubic_interpolation.h>

int main(void) {
  CHECK(datamunge_algorithms_cubic_convolution_kernel(0, -0.5) == 1.0);
  CHECK(datamunge_algorithms_cubic_convolution_kernel(1, -0.5) == 0.0);
  CHECK(datamunge_algorithms_cubic_convolution_kernel(2.5, -0.5) == 0.0);
  CHECK(datamunge_algorithms_bicubic_kernel(-0.5) == datamunge_algorithms_cubic_convolution_kernel(0.5, -0.5));
  CHECK(datamunge_algorithms_bicubic_clamp(-3, 5) == 0 && datamunge_algorithms_bicubic_clamp(7, 5) == 4);

  /* z = 2x + 3y on a 4 x 4 grid: cubic convolution reproduces linear data in the interior. */
  const double xs[4] = {0, 1, 2, 3}, ys[4] = {0, 1, 2, 3};
  double z[16];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) z[i * 4 + j] = 2 * xs[i] + 3 * ys[j];
  double v = 0;
  CHECK_OK(datamunge_algorithms_bicubic_interpolate(xs, 4, ys, 4, z, 16, 1.5, 1.25, -0.5, &v));
  CHECK_NEAR(v, 6.75, 1e-12);
  CHECK_STATUS(datamunge_algorithms_bicubic_interpolate(xs, 1, ys, 4, z, 16, 0, 0, -0.5, &v),
               DATAMUNGE_INVALID_ARGUMENT);

  const double nx[2] = {0.4, 2.6}, ny[3] = {0, 1.5, 3};
  double out[6];
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_resample_grid(xs, 4, ys, 4, z, 16, nx, 2, ny, 3, DATAMUNGE_ALGORITHMS_GRID_NEAREST,
                                              -0.5, out, &n));
  CHECK(n == 6 && out[0] == 0 && out[1] == z[0 * 4 + 2] && out[5] == z[3 * 4 + 3]);
  CHECK_OK(datamunge_algorithms_resample_grid(xs, 4, ys, 4, z, 16, nx, 2, ny, 3, DATAMUNGE_ALGORITHMS_GRID_BILINEAR,
                                              -0.5, out, &n));
  CHECK_NEAR(out[1], 0.8 + 4.5, 1e-12);
  CHECK_OK(datamunge_algorithms_resample_grid(xs, 4, ys, 4, z, 16, nx, 2, ny, 3, DATAMUNGE_ALGORITHMS_GRID_BICUBIC,
                                              -0.5, out, &n));
  CHECK_OK(datamunge_algorithms_bicubic_interpolate(xs, 4, ys, 4, z, 16, 2.6, 1.5, -0.5, &v));
  CHECK(out[4] == v);
  CHECK_STATUS(datamunge_algorithms_resample_grid(xs, 4, ys, 4, z, 15, nx, 2, ny, 3, DATAMUNGE_ALGORITHMS_GRID_NEAREST,
                                                  -0.5, out, &n),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "resample_grid: z must have xs.size() * ys.size() values");
  return check_finish();
}
