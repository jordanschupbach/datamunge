/** @file color.c
 *  @brief Colour-space and channel-layout conversions (color.h). */
#include <datamunge/image/color.h>
#include <math.h>
#include <string.h>

/** @brief std::clamp(lround(v), 0L, 255L) as a byte. */
static uint8_t color_byte(double v) {
  const long r = lround(v);
  const long t = r < 0L ? 0L : r;
  return (uint8_t)(255L < t ? 255L : t);
}

uint8_t datamunge_image_rgb_to_gray(uint8_t r, uint8_t g, uint8_t b) {
  const double luma = 0.299 * r + 0.587 * g + 0.114 * b;
  return color_byte(luma);
}

datamunge_image_HSV datamunge_image_rgb_to_hsv(uint8_t r8, uint8_t g8, uint8_t b8) {
  const double        r = r8 / 255.0, g = g8 / 255.0, b = b8 / 255.0;
  double              max_c = r, min_c = r, delta;
  datamunge_image_HSV hsv;
  if (max_c < g) max_c = g;
  if (max_c < b) max_c = b;
  if (g < min_c) min_c = g;
  if (b < min_c) min_c = b;
  delta = max_c - min_c;
  hsv.v = max_c;
  hsv.s = (max_c == 0.0) ? 0.0 : delta / max_c;
  if (delta == 0.0) hsv.h = 0.0;
  else if (max_c == r) hsv.h = 60.0 * fmod((g - b) / delta, 6.0);
  else if (max_c == g) hsv.h = 60.0 * ((b - r) / delta + 2.0);
  else hsv.h = 60.0 * ((r - g) / delta + 4.0);
  if (hsv.h < 0.0) hsv.h += 360.0;
  return hsv;
}

datamunge_image_Pixel datamunge_image_hsv_to_rgb(datamunge_image_HSV hsv) {
  const double          c = hsv.v * hsv.s, h_prime = hsv.h / 60.0;
  const double          x = c * (1.0 - fabs(fmod(h_prime, 2.0) - 1.0));
  const double          m = hsv.v - c;
  double                r1 = 0.0, g1 = 0.0, b1 = 0.0;
  datamunge_image_Pixel p;
  if (h_prime < 1.0) {
    r1 = c;
    g1 = x;
  } else if (h_prime < 2.0) {
    r1 = x;
    g1 = c;
  } else if (h_prime < 3.0) {
    g1 = c;
    b1 = x;
  } else if (h_prime < 4.0) {
    g1 = x;
    b1 = c;
  } else if (h_prime < 5.0) {
    r1 = x;
    b1 = c;
  } else {
    r1 = c;
    b1 = x;
  }
  p.r = color_byte((r1 + m) * 255.0);
  p.g = color_byte((g1 + m) * 255.0);
  p.b = color_byte((b1 + m) * 255.0);
  p.a = 255;
  return p;
}

/** @brief Copies every pixel of @p src into @p dst of @p mode, after @p map. */
static datamunge_status color_convert(datamunge_image_ImageRef src, uint8_t* dst, int mode, int to_gray, int opaque) {
  int x, y;
  for (y = 0; y < src.height; ++y)
    for (x = 0; x < src.width; ++x) {
      datamunge_image_Pixel p = {0, 0, 0, 255};
      DATAMUNGE_TRY(datamunge_image_get_pixel(src.data, src.width, src.height, src.mode, x, y, &p));
      if (to_gray) {
        p.r = datamunge_image_rgb_to_gray(p.r, p.g, p.b);
        p.g = p.b = 0;
      }
      if (opaque) p.a = 255;
      DATAMUNGE_TRY(datamunge_image_set_pixel(dst, src.width, src.height, mode, x, y, p));
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_to_grayscale(datamunge_image_ImageRef src, uint8_t* dst) {
  return color_convert(src, dst, DATAMUNGE_IMAGE_GRAYSCALE, 1, 1);
}

datamunge_status datamunge_image_to_rgb(datamunge_image_ImageRef src, uint8_t* dst) {
  return color_convert(src, dst, DATAMUNGE_IMAGE_RGB, 0, 1);
}

datamunge_status datamunge_image_to_rgba(datamunge_image_ImageRef src, uint8_t* dst) {
  return color_convert(src, dst, DATAMUNGE_IMAGE_RGBA, 0, 0);
}

void datamunge_image_split_channels(datamunge_image_ImageRef src, uint8_t* dst) {
  const size_t plane = (size_t)src.width * (size_t)src.height, n = (size_t)src.mode;
  size_t       i, c;
  for (i = 0; i < plane; ++i)
    for (c = 0; c < n; ++c) dst[c * plane + i] = src.data[i * n + c];
}

datamunge_status datamunge_image_merge_channels_check(const datamunge_image_ImageRef* planes, size_t count, int* width,
                                                      int* height) {
  size_t i;
  if (count == 0 || count > 4)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "merge_channels: expected 1 to 4 planes");
  for (i = 0; i < count; ++i)
    if (planes[i].width != planes[0].width || planes[i].height != planes[0].height)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "merge_channels: all planes must share the same dimensions");
  *width  = planes[0].width;
  *height = planes[0].height;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_merge_channels(const datamunge_image_ImageRef* planes, size_t count, uint8_t* dst) {
  int    width = 0, height = 0, x, y;
  size_t c;
  DATAMUNGE_TRY(datamunge_image_merge_channels_check(planes, count, &width, &height));
  for (y = 0; y < height; ++y)
    for (x = 0; x < width; ++x) {
      datamunge_image_Pixel p;
      uint8_t*              fields[4];
      fields[0] = &p.r;
      fields[1] = &p.g;
      fields[2] = &p.b;
      fields[3] = &p.a;
      memset(&p, 0, sizeof p);
      p.a = 255;
      for (c = 0; c < count; ++c) {
        datamunge_image_Pixel q = {0, 0, 0, 255};
        DATAMUNGE_TRY(datamunge_image_get_pixel(planes[c].data, planes[c].width, planes[c].height, planes[c].mode, x,
                                                y, &q));
        *fields[c] = q.r;
      }
      DATAMUNGE_TRY(datamunge_image_set_pixel(dst, width, height, (int)count, x, y, p));
    }
  return DATAMUNGE_OK;
}
