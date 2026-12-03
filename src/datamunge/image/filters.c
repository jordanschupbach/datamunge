/** @file filters.c
 *  @brief Convolution, edge, brightness, contrast and threshold filters (filters.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/image/filters.h>
#include <math.h>
#include <stdlib.h>

/** @brief std::clamp(v, lo, hi) for int as std::min(std::max(v, lo), hi). */
static int filters_clamp_int(int v, int lo, int hi) {
  const int t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief std::clamp(lround(v), 0L, 255L) as a byte. */
static uint8_t filters_byte(double v) {
  const long r = lround(v);
  const long t = r < 0L ? 0L : r;
  return (uint8_t)(255L < t ? 255L : t);
}

/** @brief Pixel count width * height as size_t (0 for empty images). */
static size_t filters_pixels(datamunge_image_ImageRef src) {
  return (size_t)src.width * (size_t)src.height;
}

/** @brief Grayscale copy of @p src in a library buffer (*out NULL for an empty image). */
static datamunge_status filters_gray(datamunge_image_ImageRef src, uint8_t** out) {
  const size_t     n = filters_pixels(src);
  datamunge_status s;
  *out = NULL;
  if (n == 0) return DATAMUNGE_OK;
  *out = (uint8_t*)datamunge_alloc(n);
  if (!*out) return datamunge_error(DATAMUNGE_NO_MEMORY, "image filters: out of memory");
  s = datamunge_image_to_grayscale(src, *out);
  if (s != DATAMUNGE_OK) {
    datamunge_free(*out);
    *out = NULL;
  }
  return s;
}

datamunge_status datamunge_image_box_kernel(int size, double* out) {
  size_t i, n;
  if (size <= 0 || size % 2 == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "box_kernel: size must be a positive odd number");
  n = (size_t)size * (size_t)size;
  for (i = 0; i < n; ++i) out[i] = 1.0 / (size * size);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_gaussian_kernel_size(double sigma, int* size) {
  int radius;
  if (sigma <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gaussian_kernel: sigma must be positive");
  radius = (int)ceil(3.0 * sigma);
  if (radius < 1) radius = 1; /* std::max(1, radius) */
  *size = 2 * radius + 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_gaussian_kernel(double sigma, double* out) {
  int    size = 0, radius, kx, ky;
  size_t i, n;
  double sum = 0.0;
  DATAMUNGE_TRY(datamunge_image_gaussian_kernel_size(sigma, &size));
  radius = size / 2;
  n      = (size_t)size * (size_t)size;
  for (ky = -radius; ky <= radius; ++ky) {
    for (kx = -radius; kx <= radius; ++kx) {
      const double value = exp(-(kx * kx + ky * ky) / (2.0 * sigma * sigma));
      out[(size_t)((ky + radius) * size + (kx + radius))] = value;
      sum += value;
    }
  }
  for (i = 0; i < n; ++i) out[i] /= sum;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_convolve(datamunge_image_ImageRef src, const double* kernel, size_t kernel_size,
                                          uint8_t* dst) {
  const int size = (int)lround(sqrt((double)kernel_size));
  int       radius, channels, x, y, kx, ky, c;
  if (size % 2 == 0 || (size_t)size * (size_t)size != kernel_size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "convolve: kernel must be a square odd-sized matrix");
  radius   = size / 2;
  channels = datamunge_image_channel_count(src.mode);
  for (y = 0; y < src.height; ++y) {
    for (x = 0; x < src.width; ++x) {
      double                accum[4] = {0.0, 0.0, 0.0, 0.0};
      datamunge_image_Pixel result = {0, 0, 0, 0};
      uint8_t*              fields[4];
      for (ky = -radius; ky <= radius; ++ky) {
        const int sy = filters_clamp_int(y + ky, 0, src.height - 1);
        for (kx = -radius; kx <= radius; ++kx) {
          const int             sx     = filters_clamp_int(x + kx, 0, src.width - 1);
          const double          weight = kernel[(size_t)((ky + radius) * size + (kx + radius))];
          datamunge_image_Pixel p = {0, 0, 0, 0};
          uint8_t               values[4];
          DATAMUNGE_TRY(datamunge_image_get_pixel(src.data, src.width, src.height, src.mode, sx, sy, &p));
          values[0] = p.r;
          values[1] = p.g;
          values[2] = p.b;
          values[3] = p.a;
          for (c = 0; c < channels; ++c) accum[c] += weight * values[c];
        }
      }
      DATAMUNGE_TRY(datamunge_image_get_pixel(src.data, src.width, src.height, src.mode, x, y, &result));
      fields[0] = &result.r;
      fields[1] = &result.g;
      fields[2] = &result.b;
      fields[3] = &result.a;
      for (c = 0; c < channels; ++c) *fields[c] = filters_byte(accum[c]);
      DATAMUNGE_TRY(datamunge_image_set_pixel(dst, src.width, src.height, src.mode, x, y, result));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief convolve() with a library-allocated copy of a kernel of side @p size. */
static datamunge_status filters_convolve_owned(datamunge_image_ImageRef src, double* kernel, int size,
                                               uint8_t* dst) {
  const datamunge_status s = datamunge_image_convolve(src, kernel, (size_t)size * (size_t)size, dst);
  datamunge_free(kernel);
  return s;
}

datamunge_status datamunge_image_box_blur(datamunge_image_ImageRef src, int radius, uint8_t* dst) {
  const int size = 2 * radius + 1;
  double*   kernel;
  if (size <= 0 || size % 2 == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "box_kernel: size must be a positive odd number");
  kernel = (double*)datamunge_alloc((size_t)size * (size_t)size * sizeof(double));
  if (!kernel) return datamunge_error(DATAMUNGE_NO_MEMORY, "box_blur: out of memory");
  datamunge_image_box_kernel(size, kernel);
  return filters_convolve_owned(src, kernel, size, dst);
}

datamunge_status datamunge_image_gaussian_blur(datamunge_image_ImageRef src, double sigma, uint8_t* dst) {
  int     size = 0;
  double* kernel;
  DATAMUNGE_TRY(datamunge_image_gaussian_kernel_size(sigma, &size));
  kernel = (double*)datamunge_alloc((size_t)size * (size_t)size * sizeof(double));
  if (!kernel) return datamunge_error(DATAMUNGE_NO_MEMORY, "gaussian_blur: out of memory");
  datamunge_image_gaussian_kernel(sigma, kernel);
  return filters_convolve_owned(src, kernel, size, dst);
}

datamunge_status datamunge_image_sharpen(datamunge_image_ImageRef src, double amount, uint8_t* dst) {
  const double center = 1.0 + 4.0 * amount;
  const double edge   = -amount;
  const double kernel[9] = {0.0, edge, 0.0, edge, center, edge, 0.0, edge, 0.0};
  return datamunge_image_convolve(src, kernel, 9, dst);
}

datamunge_status datamunge_image_sobel_edges(datamunge_image_ImageRef src, uint8_t* dst) {
  static const int kGx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
  static const int kGy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};
  uint8_t*         gray      = NULL;
  int              x, y, kx, ky;
  DATAMUNGE_TRY(filters_gray(src, &gray));
  for (y = 0; y < src.height; ++y) {
    for (x = 0; x < src.width; ++x) {
      int     gx = 0, gy = 0;
      double  magnitude;
      uint8_t v;
      for (ky = -1; ky <= 1; ++ky) {
        const int sy = filters_clamp_int(y + ky, 0, src.height - 1);
        for (kx = -1; kx <= 1; ++kx) {
          const int sx    = filters_clamp_int(x + kx, 0, src.width - 1);
          const int value = gray[(size_t)sy * (size_t)src.width + (size_t)sx];
          gx += kGx[ky + 1][kx + 1] * value;
          gy += kGy[ky + 1][kx + 1] * value;
        }
      }
      magnitude = sqrt((double)gx * gx + (double)gy * gy);
      v         = filters_byte(magnitude);
      dst[(size_t)y * (size_t)src.width + (size_t)x] = v;
    }
  }
  datamunge_free(gray);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_adjust_brightness(datamunge_image_ImageRef src, int delta, uint8_t* dst) {
  int x, y;
  for (y = 0; y < src.height; ++y) {
    for (x = 0; x < src.width; ++x) {
      datamunge_image_Pixel p = {0, 0, 0, 0}, q;
      DATAMUNGE_TRY(datamunge_image_get_pixel(src.data, src.width, src.height, src.mode, x, y, &p));
      q.r = (uint8_t)filters_clamp_int(p.r + delta, 0, 255);
      q.g = (uint8_t)filters_clamp_int(p.g + delta, 0, 255);
      q.b = (uint8_t)filters_clamp_int(p.b + delta, 0, 255);
      q.a = p.a;
      DATAMUNGE_TRY(datamunge_image_set_pixel(dst, src.width, src.height, src.mode, x, y, q));
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_adjust_contrast(datamunge_image_ImageRef src, double factor, uint8_t* dst) {
  int x, y;
  if (factor < 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "adjust_contrast: factor must be non-negative");
  for (y = 0; y < src.height; ++y) {
    for (x = 0; x < src.width; ++x) {
      datamunge_image_Pixel p = {0, 0, 0, 0}, q;
      DATAMUNGE_TRY(datamunge_image_get_pixel(src.data, src.width, src.height, src.mode, x, y, &p));
      q.r = filters_byte((p.r - 128.0) * factor + 128.0);
      q.g = filters_byte((p.g - 128.0) * factor + 128.0);
      q.b = filters_byte((p.b - 128.0) * factor + 128.0);
      q.a = p.a;
      DATAMUNGE_TRY(datamunge_image_set_pixel(dst, src.width, src.height, src.mode, x, y, q));
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_threshold(datamunge_image_ImageRef src, uint8_t level, uint8_t* dst) {
  uint8_t* gray = NULL;
  size_t   i, n = filters_pixels(src);
  DATAMUNGE_TRY(filters_gray(src, &gray));
  for (i = 0; i < n; ++i) dst[i] = (uint8_t)(gray[i] >= level ? 255 : 0);
  datamunge_free(gray);
  return DATAMUNGE_OK;
}
