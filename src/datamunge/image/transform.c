/** @file transform.c
 *  @brief Geometric image transforms (transform.h). */
#include <datamunge/image/transform.h>
#include <math.h>
#include <string.h>

/** @brief std::clamp(v, lo, hi) for ints as std::min(std::max(v, lo), hi). */
static int tr_clamp(int v, int lo, int hi) {
  const int t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

uint8_t datamunge_image_detail_lerp_byte(uint8_t a, uint8_t b, double t) {
  const long r = lround(a + t * (b - a));
  const long c = r < 0L ? 0L : r;
  return (uint8_t)(255L < c ? 255L : c);
}

datamunge_status datamunge_image_detail_bilinear_sample(datamunge_image_ImageRef src, double x, double y,
                                                        datamunge_image_Pixel* out) {
  const int             x0 = tr_clamp((int)floor(x), 0, src.width - 1);
  const int             y0 = tr_clamp((int)floor(y), 0, src.height - 1);
  const int             x1 = src.width - 1 < x0 + 1 ? src.width - 1 : x0 + 1;
  const int             y1 = src.height - 1 < y0 + 1 ? src.height - 1 : y0 + 1;
  const double          tx = x - x0, ty = y - y0;
  datamunge_image_Pixel p00 = {0, 0, 0, 255}, p10 = p00, p01 = p00, p11 = p00;
  DATAMUNGE_TRY(datamunge_image_get_pixel(src.data, src.width, src.height, src.mode, x0, y0, &p00));
  DATAMUNGE_TRY(datamunge_image_get_pixel(src.data, src.width, src.height, src.mode, x1, y0, &p10));
  DATAMUNGE_TRY(datamunge_image_get_pixel(src.data, src.width, src.height, src.mode, x0, y1, &p01));
  DATAMUNGE_TRY(datamunge_image_get_pixel(src.data, src.width, src.height, src.mode, x1, y1, &p11));
#define TR_MIX(f)                                                                                                    \
  datamunge_image_detail_lerp_byte(datamunge_image_detail_lerp_byte(p00.f, p10.f, tx),                               \
                                   datamunge_image_detail_lerp_byte(p01.f, p11.f, tx), ty)
  out->r = TR_MIX(r);
  out->g = TR_MIX(g);
  out->b = TR_MIX(b);
  out->a = TR_MIX(a);
#undef TR_MIX
  return DATAMUNGE_OK;
}

/** @brief Copies pixel (sx, sy) of @p src to (dx, dy) of @p dst (dw x dh, same mode). */
static datamunge_status tr_copy(datamunge_image_ImageRef src, int sx, int sy, uint8_t* dst, int dw, int dh, int dx,
                                int dy) {
  datamunge_image_Pixel p = {0, 0, 0, 255};
  DATAMUNGE_TRY(datamunge_image_get_pixel(src.data, src.width, src.height, src.mode, sx, sy, &p));
  return datamunge_image_set_pixel(dst, dw, dh, src.mode, dx, dy, p);
}

datamunge_status datamunge_image_resize(datamunge_image_ImageRef src, int new_width, int new_height,
                                        datamunge_image_ResampleFilter filter, uint8_t* dst) {
  double scale_x, scale_y;
  int    x, y;
  if (new_width <= 0 || new_height <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "resize: new dimensions must be positive");
  if (src.width == 0 || src.height == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "resize: source image must be non-empty");
  scale_x = (double)src.width / new_width;
  scale_y = (double)src.height / new_height;
  for (y = 0; y < new_height; ++y)
    for (x = 0; x < new_width; ++x) {
      if (filter == DATAMUNGE_IMAGE_RESAMPLE_NEAREST) {
        const int sx0 = (int)((x + 0.5) * scale_x), sy0 = (int)((y + 0.5) * scale_y);
        const int sx = src.width - 1 < sx0 ? src.width - 1 : sx0, sy = src.height - 1 < sy0 ? src.height - 1 : sy0;
        DATAMUNGE_TRY(tr_copy(src, sx, sy, dst, new_width, new_height, x, y));
      } else {
        const double          sx = (x + 0.5) * scale_x - 0.5, sy = (y + 0.5) * scale_y - 0.5;
        datamunge_image_Pixel p  = {0, 0, 0, 255};
        DATAMUNGE_TRY(datamunge_image_detail_bilinear_sample(src, sx, sy, &p));
        DATAMUNGE_TRY(datamunge_image_set_pixel(dst, new_width, new_height, src.mode, x, y, p));
      }
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_crop_check(datamunge_image_ImageRef src, int x, int y, int width, int height) {
  if (width <= 0 || height <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "crop: width and height must be positive");
  if (x < 0 || y < 0 || x + width > src.width || y + height > src.height)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "crop: rectangle extends outside the source image");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_crop(datamunge_image_ImageRef src, int x, int y, int width, int height, uint8_t* dst) {
  int dx, dy;
  DATAMUNGE_TRY(datamunge_image_crop_check(src, x, y, width, height));
  for (dy = 0; dy < height; ++dy)
    for (dx = 0; dx < width; ++dx) DATAMUNGE_TRY(tr_copy(src, x + dx, y + dy, dst, width, height, dx, dy));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_flip_horizontal(datamunge_image_ImageRef src, uint8_t* dst) {
  int x, y;
  for (y = 0; y < src.height; ++y)
    for (x = 0; x < src.width; ++x)
      DATAMUNGE_TRY(tr_copy(src, x, y, dst, src.width, src.height, src.width - 1 - x, y));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_flip_vertical(datamunge_image_ImageRef src, uint8_t* dst) {
  int x, y;
  for (y = 0; y < src.height; ++y)
    for (x = 0; x < src.width; ++x)
      DATAMUNGE_TRY(tr_copy(src, x, y, dst, src.width, src.height, x, src.height - 1 - y));
  return DATAMUNGE_OK;
}

/** @brief degrees modulo 360 in [0, 360). */
static int tr_normalize(int degrees) { return ((degrees % 360) + 360) % 360; }

datamunge_status datamunge_image_rotate90_size(int width, int height, int degrees, int* out_width, int* out_height) {
  const int normalized = tr_normalize(degrees);
  if (normalized != 0 && normalized != 90 && normalized != 180 && normalized != 270)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rotate90: degrees must be a multiple of 90");
  *out_width  = normalized == 90 || normalized == 270 ? height : width;
  *out_height = normalized == 90 || normalized == 270 ? width : height;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_rotate90(datamunge_image_ImageRef src, int degrees, uint8_t* dst) {
  const int normalized = tr_normalize(degrees);
  int       ow = 0, oh = 0, x, y;
  DATAMUNGE_TRY(datamunge_image_rotate90_size(src.width, src.height, degrees, &ow, &oh));
  if (normalized == 0) {
    if (src.width > 0 && src.height > 0)
      memcpy(dst, src.data, (size_t)src.width * (size_t)src.height * (size_t)datamunge_image_channel_count(src.mode));
    return DATAMUNGE_OK;
  }
  for (y = 0; y < src.height; ++y)
    for (x = 0; x < src.width; ++x) {
      if (normalized == 180)
        DATAMUNGE_TRY(tr_copy(src, x, y, dst, ow, oh, src.width - 1 - x, src.height - 1 - y));
      else if (normalized == 90)
        DATAMUNGE_TRY(tr_copy(src, x, y, dst, ow, oh, src.height - 1 - y, x));
      else
        DATAMUNGE_TRY(tr_copy(src, x, y, dst, ow, oh, y, src.width - 1 - x));
    }
  return DATAMUNGE_OK;
}

/** @brief cos and sin of @p degrees as the C++ computed them. */
static void tr_angle(double degrees, double* cos_a, double* sin_a) {
  const double k_pi = 3.14159265358979323846, radians = degrees * k_pi / 180.0;
  *cos_a = cos(radians);
  *sin_a = sin(radians);
}

datamunge_status datamunge_image_rotate_size(int width, int height, double degrees, int* out_width, int* out_height) {
  double    cos_a, sin_a, w, h, new_w, new_h;
  int       rw, rh;
  if (width == 0 || height == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rotate: source image must be non-empty");
  tr_angle(degrees, &cos_a, &sin_a);
  w           = width;
  h           = height;
  new_w       = fabs(w * cos_a) + fabs(h * sin_a);
  new_h       = fabs(w * sin_a) + fabs(h * cos_a);
  rw          = (int)round(new_w);
  rh          = (int)round(new_h);
  *out_width  = 1 < rw ? rw : 1;
  *out_height = 1 < rh ? rh : 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_rotate(datamunge_image_ImageRef src, double degrees, datamunge_image_Pixel fill_color,
                                        uint8_t* dst) {
  double cos_a, sin_a, w, h, src_cx, src_cy, out_cx, out_cy;
  int    out_w = 0, out_h = 0, x, y;
  DATAMUNGE_TRY(datamunge_image_rotate_size(src.width, src.height, degrees, &out_w, &out_h));
  DATAMUNGE_TRY(datamunge_image_fill(dst, out_w, out_h, src.mode, fill_color));
  tr_angle(degrees, &cos_a, &sin_a);
  w      = src.width;
  h      = src.height;
  src_cx = w / 2.0;
  src_cy = h / 2.0;
  out_cx = out_w / 2.0;
  out_cy = out_h / 2.0;
  for (y = 0; y < out_h; ++y)
    for (x = 0; x < out_w; ++x) {
      /* Inverse-map the destination pixel back into source space (rotate by -degrees). */
      const double dx = x + 0.5 - out_cx, dy = y + 0.5 - out_cy;
      const double sx = dx * cos_a + dy * sin_a + src_cx - 0.5;
      const double sy = -dx * sin_a + dy * cos_a + src_cy - 0.5;
      if (sx >= 0.0 && sx <= w - 1.0 && sy >= 0.0 && sy <= h - 1.0) {
        datamunge_image_Pixel p = {0, 0, 0, 255};
        DATAMUNGE_TRY(datamunge_image_detail_bilinear_sample(src, sx, sy, &p));
        DATAMUNGE_TRY(datamunge_image_set_pixel(dst, out_w, out_h, src.mode, x, y, p));
      }
    }
  return DATAMUNGE_OK;
}
