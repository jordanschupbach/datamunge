/** @file bilinear_interpolation.c
 *  @brief Validated rectangular-grid lookup and stable bilinear blending (see bilinear_interpolation.h).
 */
#include <datamunge/algorithms/bilinear_interpolation.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>

/* Monotone, exact-at-endpoints a + t (b - a) (C++20 std::lerp semantics). */
static double lerp(double a, double b, double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const double x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (x < b ? x : b);
}

static datamunge_status validate_axis(const double* axis, size_t n) {
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bilinear_interpolate: axis needs two points");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(axis[i]) || (i && !(axis[i] > axis[i - 1])))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bilinear_interpolate: axes must be finite and increasing");
  return DATAMUNGE_OK;
}

/* Lower cell index in [0, n - 2]; the end cells extend outside the axis. */
static size_t cell(const double* axis, size_t n, double q) {
  if (q <= axis[0]) return 0;
  if (q >= axis[n - 2]) return n - 2;
  size_t lo = 0, hi = n; /* first index with axis[k] > q */
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (q < axis[mid]) hi = mid;
    else lo = mid + 1;
  }
  return lo - 1;
}

static datamunge_status fraction(double lo, double hi, double q, double* t) {
  *t = (double)(((long double)q - lo) / ((long double)hi - lo));
  if (!isfinite(*t)) return datamunge_error(DATAMUNGE_OVERFLOW, "bilinear_interpolate: coordinate overflow");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_bilinear_interpolate(const double* xs, size_t nx, const double* ys, size_t ny,
                                                           const double* z, size_t nz, double x, double y,
                                                           double* out) {
  DATAMUNGE_TRY(validate_axis(xs, nx));
  DATAMUNGE_TRY(validate_axis(ys, ny));
  if (nx > ((size_t)PTRDIFF_MAX / sizeof(double)) / ny || nz != nx * ny)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bilinear_interpolate: wrong grid size");
  if (!isfinite(x) || !isfinite(y))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bilinear_interpolate: query must be finite");
  for (size_t k = 0; k < nz; ++k)
    if (!isfinite(z[k])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bilinear_interpolate: nonfinite sample");
  const size_t i = cell(xs, nx, x), j = cell(ys, ny, y);
  double tx = 0, ty = 0;
  DATAMUNGE_TRY(fraction(xs[i], xs[i + 1], x, &tx));
  DATAMUNGE_TRY(fraction(ys[j], ys[j + 1], y, &ty));
  const double a = lerp(z[i * ny + j], z[(i + 1) * ny + j], tx);
  const double b = lerp(z[i * ny + j + 1], z[(i + 1) * ny + j + 1], tx);
  const double result = lerp(a, b, ty);
  if (!isfinite(a) || !isfinite(b) || !isfinite(result))
    return datamunge_error(DATAMUNGE_OVERFLOW, "bilinear_interpolate: value overflow");
  *out = result;
  return DATAMUNGE_OK;
}
