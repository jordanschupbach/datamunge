/** @file gaussian_double.c
 *  @brief Double-buffer luma and separable Gaussian blur (see gaussian_double.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/cv/detail/gaussian_double.h>
#include <datamunge/image/color.h>
#include <datamunge/image/image.h>

#include <limits.h>
#include <math.h>
#include <string.h>

datamunge_status datamunge_cv_to_double_luma(const uint8_t* data, int width, int height, int mode, double* out) {
  size_t i = 0;
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) {
      datamunge_image_Pixel p = {0, 0, 0, 0};
      DATAMUNGE_TRY(datamunge_image_get_pixel(data, width, height, mode, x, y, &p));
      out[i++] = (double)datamunge_image_rgb_to_gray(p.r, p.g, p.b);
    }
  return DATAMUNGE_OK;
}

static int clamp_index(int v, int hi) { return v < 0 ? 0 : (hi < v ? hi : v); }

datamunge_status datamunge_cv_smooth_doubles(const double* data, size_t size, int width, int height, double sigma,
                                             double* out) {
  if (width > 0 && height > 0 && size / (size_t)width < (size_t)height)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "smooth_doubles: buffer smaller than width * height");
  const double c = ceil(3.0 * sigma);
  const int radius = (c >= 1 && c <= (double)INT_MAX) ? (int)c : 1;
  if (radius > (INT_MAX - 1) / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "smooth_doubles: kernel too large");
  const size_t ksize = 2 * (size_t)radius + 1;
  double* kernel = (double*)datamunge_alloc(ksize * sizeof(double));
  double* tmp = (double*)datamunge_alloc((size ? size : 1) * sizeof(double));
  if (!kernel || !tmp) {
    datamunge_free(kernel);
    datamunge_free(tmp);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  double sum = 0.0;
  for (int i = -radius; i <= radius; ++i) {
    /* -(i*i) as an exact integer value: +0 at the centre, so 0/0 keeps the oracle's NaN sign. */
    const double num = i == 0 ? 0.0 : -((double)i * (double)i);
    const double v = exp(num / (2.0 * sigma * sigma));
    kernel[i + radius] = v;
    sum += v;
  }
  for (size_t k = 0; k < ksize; ++k) kernel[k] /= sum;
  for (size_t k = 0; k < size; ++k) tmp[k] = out[k] = 0.0;
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) {
      double acc = 0.0;
      for (int k = -radius; k <= radius; ++k) {
        const int sx = clamp_index(x + k, width - 1);
        acc += kernel[k + radius] * data[(size_t)y * (size_t)width + (size_t)sx];
      }
      tmp[(size_t)y * (size_t)width + (size_t)x] = acc;
    }
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) {
      double acc = 0.0;
      for (int k = -radius; k <= radius; ++k) {
        const int sy = clamp_index(y + k, height - 1);
        acc += kernel[k + radius] * tmp[(size_t)sy * (size_t)width + (size_t)x];
      }
      out[(size_t)y * (size_t)width + (size_t)x] = acc;
    }
  datamunge_free(kernel);
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}
