/** @file filtered_back_projection.c
 *  @brief Checked finite projection geometry and shared Ram-Lak/filter/gather kernels.
 */
#include <datamunge/algorithms/filtered_back_projection.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>

static const double tomo_pi = 3.141592653589793238462643383279502884;

/** @brief Element limits matching std::vector<double> and std::vector<std::vector<double>>. */
#define TOMO_MAX_DOUBLES ((size_t)PTRDIFF_MAX / sizeof(double))
#define TOMO_MAX_ROWS ((size_t)PTRDIFF_MAX / (3 * sizeof(void*)))

static datamunge_status tomo_pixels(int N, size_t* out) {
  if (N <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tomography image side must be positive");
  const size_t n = (size_t)N;
  if (n > TOMO_MAX_DOUBLES / n)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tomography pixel count exceeds container limits");
  *out = n * n;
  return DATAMUNGE_OK;
}

static datamunge_status tomo_geometry(size_t views, size_t detectors) {
  if (!detectors) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tomography detector count must be positive");
  if (views > TOMO_MAX_ROWS || detectors > TOMO_MAX_DOUBLES || (views && detectors > TOMO_MAX_DOUBLES / views))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tomography sinogram geometry exceeds container limits");
  return DATAMUNGE_OK;
}

static datamunge_status tomo_views(const double* angles, size_t angle_count, int detectors) {
  if (detectors <= 0 || angle_count == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tomography requires detectors and nonempty angles");
  DATAMUNGE_TRY(tomo_geometry(angle_count, (size_t)detectors));
  for (size_t i = 0; i < angle_count; ++i)
    if (!isfinite(angles[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tomography angles must be finite");
  return DATAMUNGE_OK;
}

static datamunge_status tomo_rectangle(const double* const* s, const size_t* widths, size_t row_count, size_t rows,
                                       size_t columns) {
  if (row_count != rows) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tomography view count mismatch");
  for (size_t i = 0; i < row_count; ++i) {
    if (widths[i] != columns)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tomography detector row width mismatch");
    for (size_t j = 0; j < columns; ++j)
      if (!isfinite(s[i][j])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tomography samples must be finite");
  }
  return DATAMUNGE_OK;
}

/** @brief Detector coordinate floor/fraction; *supported false outside [-1, D). */
static datamunge_status tomo_weights(int r, int c, double center, double dcen, double ct, double st, int detectors,
                                     bool* supported, int* lower, double* fraction) {
  const double x = c - center, y = r - center, s = x * ct + y * st + dcen;
  if (!isfinite(s)) return datamunge_error(DATAMUNGE_OVERFLOW, "tomography detector coordinate is nonfinite");
  if (s < -1.0 || s >= detectors) {
    *supported = false;
    return DATAMUNGE_OK;
  }
  *supported = true;
  *lower = (int)floor(s);
  *fraction = s - *lower;
  return DATAMUNGE_OK;
}

static datamunge_status tomo_finite(double value) {
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_OVERFLOW, "tomography finite-input accumulation overflow");
  return DATAMUNGE_OK;
}

static double* tomo_zeros(size_t count) { return (double*)datamunge_calloc(count ? count : 1, sizeof(double)); }

static datamunge_status tomo_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "tomography: out of memory"); }

/** @brief Ram-Lak filters validated rows into a fresh row-major array. */
static datamunge_status tomo_filter(const double* const* s, size_t rows, size_t width, double** out) {
  const size_t half = width - 1;
  if (half > (TOMO_MAX_DOUBLES - 1) / 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tomography filter kernel exceeds vector limits");
  double* h = tomo_zeros(2 * half + 1);
  if (!h) return tomo_oom();
  const ptrdiff_t signed_half = (ptrdiff_t)half;
  for (ptrdiff_t n = -signed_half; n <= signed_half; ++n) {
    double value = 0;
    if (!n) value = .25;
    else if (n % 2 != 0) value = -1.0 / (tomo_pi * tomo_pi * (double)n * (double)n);
    h[n + signed_half] = value;
  }
  double* filtered = tomo_zeros(rows * width);
  if (!filtered) {
    datamunge_free(h);
    return tomo_oom();
  }
  for (size_t ai = 0; ai < rows; ++ai)
    for (size_t d = 0; d < width; ++d) {
      double acc = 0;
      for (size_t dp = 0; dp < width; ++dp) {
        const size_t index = d >= dp ? half + (d - dp) : half - (dp - d);
        acc += s[ai][dp] * h[index];
        const datamunge_status st = tomo_finite(acc);
        if (st != DATAMUNGE_OK) {
          datamunge_free(h);
          datamunge_free(filtered);
          return st;
        }
      }
      filtered[ai * width + d] = acc;
    }
  datamunge_free(h);
  *out = filtered;
  return DATAMUNGE_OK;
}

/** @brief Gathers validated rows (row ai at s[ai]) onto an N x N image. */
static datamunge_status tomo_gather(const double* const* s, int N, const double* angles, size_t angle_count,
                                    int detectors, size_t count, double** out) {
  double* image = tomo_zeros(count);
  if (!image) return tomo_oom();
  const double center = (N - 1) / 2.0, dcen = (detectors - 1) / 2.0, scale = tomo_pi / (double)angle_count;
  for (size_t ai = 0; ai < angle_count; ++ai) {
    const double ct = cos(angles[ai]), st = sin(angles[ai]);
    const double* fv = s[ai];
    for (int r = 0; r < N; ++r)
      for (int c = 0; c < N; ++c) {
        bool supported = false;
        int lower = 0;
        double fraction = 0;
        datamunge_status status = tomo_weights(r, c, center, dcen, ct, st, detectors, &supported, &lower, &fraction);
        if (status != DATAMUNGE_OK) goto fail;
        if (!supported) continue;
        double value = 0;
        if (lower >= 0 && lower < detectors) value += fv[lower] * (1 - fraction);
        if (lower + 1 >= 0 && lower + 1 < detectors) value += fv[lower + 1] * fraction;
        status = tomo_finite(value);
        if (status != DATAMUNGE_OK) goto fail;
        double* pixel = &image[(size_t)r * (size_t)N + (size_t)c];
        *pixel += scale * value;
        status = tomo_finite(*pixel);
        if (status != DATAMUNGE_OK) goto fail;
        continue;
      fail:
        datamunge_free(image);
        return status;
      }
  }
  *out = image;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_disk_phantom(int N, double radius, double intensity, double** out) {
  size_t count = 0;
  DATAMUNGE_TRY(tomo_pixels(N, &count));
  if (!isfinite(radius) || radius < 0 || !isfinite(intensity))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "disk phantom needs finite nonnegative radius and finite intensity");
  double* image = tomo_zeros(count);
  if (!image) return tomo_oom();
  const double center = (N - 1) / 2.0;
  for (int r = 0; r < N; ++r)
    for (int c = 0; c < N; ++c)
      if (hypot(c - center, r - center) <= radius) image[(size_t)r * (size_t)N + (size_t)c] = intensity;
  *out = image;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_parallel_projection_angles(size_t count, double** out) {
  if (!count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "projection angle count must be positive");
  if (count > TOMO_MAX_DOUBLES) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "projection angles exceed vector limits");
  double* a = (double*)datamunge_alloc(count * sizeof *a);
  if (!a) return tomo_oom();
  for (size_t i = 0; i < count; ++i) {
    const double value = tomo_pi * (double)i / (double)count;
    a[i] = value < tomo_pi ? value : nextafter(tomo_pi, 0.0);
  }
  *out = a;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_radon_transform(const double* image, size_t image_size, int N,
                                                      const double* angles, size_t angle_count, int detectors,
                                                      double** out) {
  size_t count = 0;
  DATAMUNGE_TRY(tomo_pixels(N, &count));
  DATAMUNGE_TRY(tomo_views(angles, angle_count, detectors));
  if (image_size != count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tomography pixel input must have N*N values");
  for (size_t i = 0; i < image_size; ++i)
    if (!isfinite(image[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tomography pixels must be finite");
  const size_t D = (size_t)detectors;
  double* s = tomo_zeros(angle_count * D);
  if (!s) return tomo_oom();
  const double center = (N - 1) / 2.0, dcen = (detectors - 1) / 2.0;
  for (size_t ai = 0; ai < angle_count; ++ai) {
    const double ct = cos(angles[ai]), st = sin(angles[ai]);
    double* row = s + ai * D;
    for (int r = 0; r < N; ++r)
      for (int c = 0; c < N; ++c) {
        const double value = image[(size_t)r * (size_t)N + (size_t)c];
        if (value == 0.0) continue;
        bool supported = false;
        int lower = 0;
        double fraction = 0;
        datamunge_status status = tomo_weights(r, c, center, dcen, ct, st, detectors, &supported, &lower, &fraction);
        if (status != DATAMUNGE_OK) goto fail;
        if (!supported) continue;
        if (lower >= 0 && lower < detectors) {
          row[lower] += value * (1 - fraction);
          status = tomo_finite(row[lower]);
          if (status != DATAMUNGE_OK) goto fail;
        }
        if (lower + 1 >= 0 && lower + 1 < detectors) {
          row[lower + 1] += value * fraction;
          status = tomo_finite(row[lower + 1]);
          if (status != DATAMUNGE_OK) goto fail;
        }
        continue;
      fail:
        datamunge_free(s);
        return status;
      }
  }
  *out = s;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_ram_lak_filter(const double* const* rows, const size_t* widths, size_t row_count,
                                                     double** out, size_t* width) {
  if (!row_count) {
    *out = NULL;
    *width = 0;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(tomo_geometry(row_count, widths[0]));
  DATAMUNGE_TRY(tomo_rectangle(rows, widths, row_count, row_count, widths[0]));
  DATAMUNGE_TRY(tomo_filter(rows, row_count, widths[0], out));
  *width = widths[0];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_back_projection(const double* const* rows, const size_t* widths,
                                                      size_t row_count, int N, const double* angles,
                                                      size_t angle_count, int detectors, double** out) {
  size_t count = 0;
  DATAMUNGE_TRY(tomo_pixels(N, &count));
  DATAMUNGE_TRY(tomo_views(angles, angle_count, detectors));
  DATAMUNGE_TRY(tomo_rectangle(rows, widths, row_count, angle_count, (size_t)detectors));
  return tomo_gather(rows, N, angles, angle_count, detectors, count, out);
}

datamunge_status datamunge_algorithms_filtered_back_projection(const double* const* rows, const size_t* widths,
                                                               size_t row_count, int N, const double* angles,
                                                               size_t angle_count, int detectors, double** out) {
  size_t count = 0;
  DATAMUNGE_TRY(tomo_pixels(N, &count));
  DATAMUNGE_TRY(tomo_views(angles, angle_count, detectors));
  DATAMUNGE_TRY(tomo_rectangle(rows, widths, row_count, angle_count, (size_t)detectors));
  double* filtered = NULL;
  DATAMUNGE_TRY(tomo_filter(rows, angle_count, (size_t)detectors, &filtered));
  const double** frows = (const double**)datamunge_alloc(angle_count * sizeof *frows);
  if (!frows) {
    datamunge_free(filtered);
    return tomo_oom();
  }
  for (size_t i = 0; i < angle_count; ++i) frows[i] = filtered + i * (size_t)detectors;
  const datamunge_status st = tomo_gather(frows, N, angles, angle_count, detectors, count, out);
  datamunge_free(frows);
  datamunge_free(filtered);
  return st;
}
