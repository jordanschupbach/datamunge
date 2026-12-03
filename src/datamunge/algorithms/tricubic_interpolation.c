/** @file tricubic_interpolation.c
 *  @brief Separable tricubic interpolation (C port of tricubic_interpolation.hpp and
 *         tricubic_example.cpp).
 */
#include <datamunge/algorithms/tricubic_interpolation.h>
#include <datamunge/algorithms/bicubic_interpolation.h>
#include <math.h>

static datamunge_status invalid(const char* m) { return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", m); }

datamunge_status datamunge_algorithms_tricubic_work(const double* xs, size_t nx, const double* ys, size_t ny,
                                                    const double* zs, size_t nz, const double* v, size_t nv,
                                                    double x, double y, double z, size_t* indices, double* weights,
                                                    double* value) {
  if (!isfinite(x) || !isfinite(y) || !isfinite(z)) return invalid("tricubic: nonfinite query");
  const double* axes[3] = {xs, ys, zs};
  const size_t sizes[3] = {nx, ny, nz};
  size_t cells = 1;
  for (int a = 0; a < 3; ++a) {
    const double* axis = axes[a];
    const size_t n = sizes[a];
    if (n < 2 || n > 1000000) return invalid("tricubic: axis size");
    if (cells > 1000000 / n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tricubic: volume limit");
    cells *= n;
    const double h = axis[1] - axis[0];
    if (!isfinite(h) || h <= 0) return invalid("tricubic: spacing");
    for (size_t i = 0; i < n; ++i)
      if (!isfinite(axis[i]) || (i && (!(axis[i] > axis[i - 1]) || fabs((axis[i] - axis[i - 1]) - h) > 1e-10 * h)))
        return invalid("tricubic: nonuniform axis");
  }
  if (nv != cells) return invalid("tricubic: volume shape");
  for (size_t i = 0; i < nv; ++i)
    if (!isfinite(v[i])) return invalid("tricubic: nonfinite volume");
  if (x < xs[0] || x > xs[nx - 1] || y < ys[0] || y > ys[ny - 1] || z < zs[0] || z > zs[nz - 1])
    return invalid("tricubic: query outside volume");
  const double hx = xs[1] - xs[0], hy = ys[1] - ys[0], hz = zs[1] - zs[0];
  const double fx = (x - xs[0]) / hx, fy = (y - ys[0]) / hy, fz = (z - zs[0]) / hz;
  const long ix = (long)floor(fx), iy = (long)floor(fy), iz = (long)floor(fz);
  const double tx = fx - (double)ix, ty = fy - (double)iy, tz = fz - (double)iz;
  double result = 0.0;
  size_t k = 0;
  for (int l = -1; l <= 2; ++l) {
    const double wx = datamunge_algorithms_bicubic_kernel(tx - l);
    const size_t gi = datamunge_algorithms_bicubic_clamp(ix + l, nx);
    double sy = 0.0;
    for (int m = -1; m <= 2; ++m) {
      const double wy = datamunge_algorithms_bicubic_kernel(ty - m);
      const size_t gj = datamunge_algorithms_bicubic_clamp(iy + m, ny);
      double sz = 0.0;
      for (int n = -1; n <= 2; ++n) {
        const double wz = datamunge_algorithms_bicubic_kernel(tz - n);
        const size_t gk = datamunge_algorithms_bicubic_clamp(iz + n, nz);
        const size_t index = (gi * ny + gj) * nz + gk;
        if (indices) indices[k] = index;
        if (weights) weights[k] = wx * wy * wz;
        ++k;
        sz += wz * v[index];
      }
      sy += wy * sz;
    }
    result += wx * sy;
  }
  if (!isfinite(result)) return datamunge_error(DATAMUNGE_OVERFLOW, "tricubic: result overflow");
  *value = result;
  return DATAMUNGE_OK;
}

static double field(double x, double y, double z) {
  return exp(-.08 * (x * x + y * y + z * z)) * cos(.6 * x + .4 * y - .3 * z);
}

datamunge_status datamunge_algorithms_tricubic_example(double* xo, double* truth, double* cubic, double* linear_out) {
  double axis[9];
  for (int i = 0; i < 9; ++i) axis[i] = i * .7 - 2.8;
  double vol[729];
  for (int i = 0; i < 9; ++i)
    for (int j = 0; j < 9; ++j)
      for (int k = 0; k < 9; ++k) vol[(i * 9 + j) * 9 + k] = field(axis[i], axis[j], axis[k]);
  for (int p = 0; p <= 100; ++p) {
    const double x = -2.5 + .05 * p, y = .35, z = -.5;
    const long ix = (long)((x - axis[0]) / .7), iy = (long)((y - axis[0]) / .7), iz = (long)((z - axis[0]) / .7);
    const double tx = (x - axis[ix]) / .7, ty = (y - axis[iy]) / .7, tz = (z - axis[iz]) / .7;
    double linear = 0;
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        for (int k = 0; k < 2; ++k)
          linear += (i ? tx : 1 - tx) * (j ? ty : 1 - ty) * (k ? tz : 1 - tz) *
                    vol[((ix + i) * 9 + iy + j) * 9 + iz + k];
    xo[p] = x;
    truth[p] = field(x, y, z);
    DATAMUNGE_TRY(datamunge_algorithms_tricubic_work(axis, 9, axis, 9, axis, 9, vol, 729, x, y, z, NULL, NULL, &cubic[p]));
    linear_out[p] = linear;
  }
  return DATAMUNGE_OK;
}
