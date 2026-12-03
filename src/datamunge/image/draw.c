/** @file draw.c
 *  @brief Raster drawing primitives (draw.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/image/draw.h>
#include <math.h>
#include <stdlib.h>

datamunge_status datamunge_image_detail_set_pixel_clipped(uint8_t* data, int width, int height, int mode, int x, int y,
                                                          datamunge_image_Pixel color) {
  if (x >= 0 && x < width && y >= 0 && y < height)
    return datamunge_image_set_pixel(data, width, height, mode, x, y, color);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_detail_stamp(uint8_t* data, int width, int height, int mode, int cx, int cy,
                                              datamunge_image_Pixel color, int thickness) {
  const int half = thickness / 2;
  int       dx, dy;
  for (dy = -half; dy <= half; ++dy)
    for (dx = -half; dx <= half; ++dx)
      DATAMUNGE_TRY(datamunge_image_detail_set_pixel_clipped(data, width, height, mode, cx + dx, cy + dy, color));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_draw_line(uint8_t* data, int width, int height, int mode, int x0, int y0, int x1,
                                           int y1, datamunge_image_Pixel color, int thickness) {
  const int dx = abs(x1 - x0), dy = -abs(y1 - y0);
  const int sx = (x0 < x1) ? 1 : -1, sy = (y0 < y1) ? 1 : -1;
  int       err = dx + dy, x = x0, y = y0;
  for (;;) {
    int e2;
    if (thickness <= 1) DATAMUNGE_TRY(datamunge_image_detail_set_pixel_clipped(data, width, height, mode, x, y, color));
    else DATAMUNGE_TRY(datamunge_image_detail_stamp(data, width, height, mode, x, y, color, thickness));
    if (x == x1 && y == y1) break;
    e2 = 2 * err;
    if (e2 >= dy) {
      err += dy;
      x += sx;
    }
    if (e2 <= dx) {
      err += dx;
      y += sy;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_draw_rectangle(uint8_t* data, int width, int height, int mode, int x0, int y0,
                                                int x1, int y1, datamunge_image_Pixel color, int filled) {
  int x, y;
  if (x0 > x1) {
    const int t = x0;
    x0          = x1;
    x1          = t;
  }
  if (y0 > y1) {
    const int t = y0;
    y0          = y1;
    y1          = t;
  }
  if (filled) {
    for (y = y0; y <= y1; ++y)
      for (x = x0; x <= x1; ++x)
        DATAMUNGE_TRY(datamunge_image_detail_set_pixel_clipped(data, width, height, mode, x, y, color));
  } else {
    for (x = x0; x <= x1; ++x) {
      DATAMUNGE_TRY(datamunge_image_detail_set_pixel_clipped(data, width, height, mode, x, y0, color));
      DATAMUNGE_TRY(datamunge_image_detail_set_pixel_clipped(data, width, height, mode, x, y1, color));
    }
    for (y = y0; y <= y1; ++y) {
      DATAMUNGE_TRY(datamunge_image_detail_set_pixel_clipped(data, width, height, mode, x0, y, color));
      DATAMUNGE_TRY(datamunge_image_detail_set_pixel_clipped(data, width, height, mode, x1, y, color));
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_draw_circle(uint8_t* data, int width, int height, int mode, int cx, int cy,
                                             int radius, datamunge_image_Pixel color, int filled) {
  int x, y, err = 0;
  if (radius < 0) return DATAMUNGE_OK;
  if (filled) {
    const long r_sq = (long)radius * radius;
    for (y = -radius; y <= radius; ++y)
      for (x = -radius; x <= radius; ++x)
        if ((long)x * x + (long)y * y <= r_sq)
          DATAMUNGE_TRY(datamunge_image_detail_set_pixel_clipped(data, width, height, mode, cx + x, cy + y, color));
    return DATAMUNGE_OK;
  }
  x = radius;
  y = 0;
  while (x >= y) {
    DATAMUNGE_TRY(datamunge_image_detail_set_pixel_clipped(data, width, height, mode, cx + x, cy + y, color));
    DATAMUNGE_TRY(datamunge_image_detail_set_pixel_clipped(data, width, height, mode, cx + y, cy + x, color));
    DATAMUNGE_TRY(datamunge_image_detail_set_pixel_clipped(data, width, height, mode, cx - y, cy + x, color));
    DATAMUNGE_TRY(datamunge_image_detail_set_pixel_clipped(data, width, height, mode, cx - x, cy + y, color));
    DATAMUNGE_TRY(datamunge_image_detail_set_pixel_clipped(data, width, height, mode, cx - x, cy - y, color));
    DATAMUNGE_TRY(datamunge_image_detail_set_pixel_clipped(data, width, height, mode, cx - y, cy - x, color));
    DATAMUNGE_TRY(datamunge_image_detail_set_pixel_clipped(data, width, height, mode, cx + y, cy - x, color));
    DATAMUNGE_TRY(datamunge_image_detail_set_pixel_clipped(data, width, height, mode, cx + x, cy - y, color));
    if (err <= 0) {
      y += 1;
      err += 2 * y + 1;
    }
    if (err > 0) {
      x -= 1;
      err -= 2 * x + 1;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_draw_polygon(uint8_t* data, int width, int height, int mode, const int* points,
                                              size_t count, datamunge_image_Pixel color, int filled) {
  datamunge_status status = DATAMUNGE_OK;
  double*          xs;
  int              min_y, max_y, y;
  size_t           i;
  if (count < 3) return DATAMUNGE_OK;
  if (!filled) {
    for (i = 0; i < count; ++i) {
      const size_t j = (i + 1) % count;
      DATAMUNGE_TRY(datamunge_image_draw_line(data, width, height, mode, points[2 * i], points[2 * i + 1],
                                              points[2 * j], points[2 * j + 1], color, 1));
    }
    return DATAMUNGE_OK;
  }
  min_y = max_y = points[1];
  for (i = 0; i < count; ++i) {
    const int py = points[2 * i + 1];
    if (py < min_y) min_y = py;
    if (max_y < py) max_y = py;
  }
  xs = (double*)datamunge_alloc(count * sizeof(double));
  if (!xs) return datamunge_error(DATAMUNGE_NO_MEMORY, "draw_polygon: out of memory");
  for (y = min_y; y <= max_y && status == DATAMUNGE_OK; ++y) {
    size_t m = 0, k;
    for (i = 0; i < count; ++i) {
      const size_t j  = (i + 1) % count;
      const int    x0 = points[2 * i], y0 = points[2 * i + 1], x1 = points[2 * j], y1 = points[2 * j + 1];
      if ((y0 <= y && y1 > y) || (y1 <= y && y0 > y)) {
        const double t = (double)(y - y0) / (y1 - y0);
        xs[m++]        = x0 + t * (x1 - x0);
      }
    }
    for (k = 1; k < m; ++k) { /* insertion sort (sorted values are unique) */
      const double v = xs[k];
      size_t       q = k;
      while (q > 0 && v < xs[q - 1]) {
        xs[q] = xs[q - 1];
        --q;
      }
      xs[q] = v;
    }
    for (k = 0; k + 1 < m && status == DATAMUNGE_OK; k += 2) {
      const int x_start = (int)ceil(xs[k] - 0.5), x_end = (int)floor(xs[k + 1] - 0.5);
      int       x;
      for (x = x_start; x <= x_end && status == DATAMUNGE_OK; ++x)
        status = datamunge_image_detail_set_pixel_clipped(data, width, height, mode, x, y, color);
    }
  }
  datamunge_free(xs);
  return status;
}
