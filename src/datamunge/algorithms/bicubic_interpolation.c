/** @file bicubic_interpolation.c
 *  @brief Cubic-convolution kernel, bicubic interpolation and grid resampling.
 */
#include <datamunge/algorithms/bicubic_interpolation.h>
#include <datamunge/algorithms/bilinear_interpolation.h>

#include <math.h>

double datamunge_algorithms_cubic_convolution_kernel(double t, double a) {
  t = fabs(t);
  if (t <= 1.0) return ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0;
  if (t < 2.0) return (((t - 5.0) * t + 8.0) * t - 4.0) * a;
  return 0.0;
}

/** @brief Separable 4x4 convolution with edge clamping (sizes already checked). */
static double bicubic(const double* xs, size_t nx, const double* ys, size_t ny, const double* z, double x, double y,
                      double a) {
  const double hx = xs[1] - xs[0], hy = ys[1] - ys[0];
  const double fx = (x - xs[0]) / hx, fy = (y - ys[0]) / hy;
  const long ix = (long)floor(fx), iy = (long)floor(fy);
  const double tx = fx - (double)ix, ty = fy - (double)iy;
  double wy[4];
  size_t gj[4];
  for (int n = -1; n <= 2; ++n) {
    wy[n + 1] = datamunge_algorithms_cubic_convolution_kernel(ty - n, a);
    gj[n + 1] = datamunge_algorithms_bicubic_clamp(iy + n, ny);
  }
  double result = 0.0;
  for (int m = -1; m <= 2; ++m) {
    const double wx = datamunge_algorithms_cubic_convolution_kernel(tx - m, a);
    const size_t gi = datamunge_algorithms_bicubic_clamp(ix + m, nx);
    double row = 0.0;
    for (int n = 0; n < 4; ++n) row += wy[n] * z[gi * ny + gj[n]];
    result += wx * row;
  }
  return result;
}

datamunge_status datamunge_algorithms_bicubic_interpolate(const double* xs, size_t nx, const double* ys, size_t ny,
                                                          const double* z, size_t nz, double x, double y, double a,
                                                          double* out) {
  if (nx < 2 || ny < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bicubic_interpolate: each axis needs at least 2 lines");
  if (nz / nx < ny)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bicubic_interpolate: z must have xs.size() * ys.size() values");
  *out = bicubic(xs, nx, ys, ny, z, x, y, a);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_resample_grid(const double* xs, size_t nx, const double* ys, size_t ny,
                                                    const double* z, size_t nz, const double* new_xs, size_t new_nx,
                                                    const double* new_ys, size_t new_ny,
                                                    datamunge_algorithms_GridInterpolation method, double a,
                                                    double* out, size_t* out_size) {
  if (nx < 2 || ny < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "resample_grid: each axis needs at least 2 lines");
  if (nz != nx * ny)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "resample_grid: z must have xs.size() * ys.size() values");
  const double hx = xs[1] - xs[0], hy = ys[1] - ys[0];
  size_t k = 0;
  for (size_t p = 0; p < new_nx; ++p) {
    const double x = new_xs[p];
    for (size_t q = 0; q < new_ny; ++q) {
      const double y = new_ys[q];
      switch (method) {
        case DATAMUNGE_ALGORITHMS_GRID_NEAREST: {
          const size_t i = datamunge_algorithms_bicubic_clamp(lround((x - xs[0]) / hx), nx);
          const size_t j = datamunge_algorithms_bicubic_clamp(lround((y - ys[0]) / hy), ny);
          out[k++] = z[i * ny + j];
          break;
        }
        case DATAMUNGE_ALGORITHMS_GRID_BILINEAR:
          DATAMUNGE_TRY(datamunge_algorithms_bilinear_interpolate(xs, nx, ys, ny, z, nz, x, y, &out[k]));
          ++k;
          break;
        case DATAMUNGE_ALGORITHMS_GRID_BICUBIC: out[k++] = bicubic(xs, nx, ys, ny, z, x, y, a); break;
      }
    }
  }
  *out_size = k;
  return DATAMUNGE_OK;
}
