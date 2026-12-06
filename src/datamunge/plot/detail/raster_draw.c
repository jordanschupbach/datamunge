/** @file raster_draw.c
 *  @brief Drawing and resampling on packed RGB8 plot rasters.
 */
#include "raster_draw.h"

#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdbool.h>
#include <stdlib.h>

/** @brief Returns the greater of two values, retaining the first on ties. */
static double max_double(double a, double b) { return a < b ? b : a; }
/** @brief Returns the lesser of two values, retaining the first on ties. */
static double min_double(double a, double b) { return b < a ? b : a; }
/** @brief Returns the greater of two pixel coordinates. */
static int max_int(int a, int b) { return a < b ? b : a; }
/** @brief Returns the lesser of two pixel coordinates. */
static int min_int(int a, int b) { return b < a ? b : a; }
/** @brief Bounds opacity or an interpolation weight to [0, 1]. */
static double unit_double(double value) { return min_double(max_double(value, 0.0), 1.0); }
/** @brief Bounds an RGB channel to the range of an unsigned byte. */
static uint8_t channel_byte(int value) { return (uint8_t)(value < 0 ? 0 : value > 255 ? 255 : value); }

void datamunge_plot_raster_device_span(double scale, int lo, int hi, int* first, int* last) {
  if (scale == 1.0) {
    *first = lo;
    *last = hi;
  } else {
    *first = (int)floor(lo * scale);
    *last = (int)ceil((hi + 1.0) * scale) - 1;
  }
}

/** @brief Overwrites the RGB channels at an already validated pixel address. */
static void store_pixel(uint8_t* pixel, datamunge_plot_RGB color) {
  pixel[0] = channel_byte(color.r);
  pixel[1] = channel_byte(color.g);
  pixel[2] = channel_byte(color.b);
}

void datamunge_plot_raster_fill(datamunge_plot_Raster raster, datamunge_plot_RGB color) {
  const uint8_t red = channel_byte(color.r);
  const uint8_t green = channel_byte(color.g);
  const uint8_t blue = channel_byte(color.b);
  const size_t count = raster.width * raster.height;
  for (size_t i = 0; i < count; ++i) {
    raster.pixels[i * 3] = red;
    raster.pixels[i * 3 + 1] = green;
    raster.pixels[i * 3 + 2] = blue;
  }
}

/** @brief Gets the address of a pixel, with NULL for positions outside the raster. */
static inline uint8_t* pixel_at(datamunge_plot_Raster raster, int x, int y) {
  if (x < 0 || y < 0 || (size_t)x >= raster.width || (size_t)y >= raster.height) return NULL;
  return raster.pixels + ((size_t)y * raster.width + (size_t)x) * 3;
}

/** @brief Blends the channels at an already validated pixel address. */
static inline void blend_at(uint8_t* pixel, datamunge_plot_RGB color, double alpha) {
  const double remain = 1.0 - alpha;
  pixel[0] = (uint8_t)lround((double)pixel[0] * remain + channel_byte(color.r) * alpha);
  pixel[1] = (uint8_t)lround((double)pixel[1] * remain + channel_byte(color.g) * alpha);
  pixel[2] = (uint8_t)lround((double)pixel[2] * remain + channel_byte(color.b) * alpha);
}

/** @brief Blends at a clipped device position, with opacity bounded to [0, 1]. */
static inline void blend_pixel(datamunge_plot_Raster raster, int x, int y,
    datamunge_plot_RGB color, double opacity) {
  if (opacity <= 0.0) return;
  uint8_t* pixel = pixel_at(raster, x, y);
  if (pixel) blend_at(pixel, color, unit_double(opacity));
}

void datamunge_plot_raster_blend_pixel(datamunge_plot_Raster raster, int x, int y,
    datamunge_plot_RGB color, double opacity) {
  blend_pixel(raster, x, y, color, opacity);
}

/** @brief Converts two logical coordinates to an ordered device span. */
static void ordered_span(double scale, int a, int b, int* first, int* last) {
  if (a > b) datamunge_plot_raster_device_span(scale, b, a, first, last);
  else datamunge_plot_raster_device_span(scale, a, b, first, last);
}

void datamunge_plot_raster_rect(datamunge_plot_Raster raster,
    int x0, int y0, int x1, int y1, datamunge_plot_RGB color, double opacity) {
  if (opacity <= 0.0 || !raster.width || !raster.height) return;
  ordered_span(raster.scale, x0, x1, &x0, &x1);
  ordered_span(raster.scale, y0, y1, &y0, &y1);
  x0 = x0 < 0 ? 0 : x0;
  y0 = y0 < 0 ? 0 : y0;
  x1 = x1 >= (int)raster.width ? (int)raster.width - 1 : x1;
  y1 = y1 >= (int)raster.height ? (int)raster.height - 1 : y1;
  for (int y = y0; y <= y1; ++y) {
    for (int x = x0; x <= x1; ++x) {
      uint8_t* pixel = raster.pixels + ((size_t)y * raster.width + (size_t)x) * 3;
      if (opacity < 1.0) blend_at(pixel, color, opacity);
      else store_pixel(pixel, color);
    }
  }
}

/** @brief Draws a disc in device coordinates using four-by-four pixel samples. */
static void draw_circle_device(datamunge_plot_Raster image, double cx, double cy, double radius, datamunge_plot_RGB color) {
  const int samples_per_axis = 4;
  const double radius_squared = radius * radius;
  const int x_begin = (int)floor(cx - radius - 0.5);
  const int x_end = (int)ceil(cx + radius + 0.5);
  const int y_begin = (int)floor(cy - radius - 0.5);
  const int y_end = (int)ceil(cy + radius + 0.5);
  for (int y = y_begin; y <= y_end; ++y) {
    for (int x = x_begin; x <= x_end; ++x) {
      int covered_samples = 0;
      for (int sample_y = 0; sample_y < samples_per_axis; ++sample_y) {
        for (int sample_x = 0; sample_x < samples_per_axis; ++sample_x) {
          const double px = (double)x
                          + ((double)sample_x + 0.5) / samples_per_axis;
          const double py = (double)y
                          + ((double)sample_y + 0.5) / samples_per_axis;
          const double dx = px - cx;
          const double dy = py - cy;
          if (dx * dx + dy * dy <= radius_squared) {
            ++covered_samples;
          }
        }
      }
      if (covered_samples != 0) {
        blend_pixel(
            image, x, y, color, unit_double(color.alpha) *
                (double)covered_samples / (samples_per_axis * samples_per_axis));
      }
    }
  }
}

/// @brief Disc of logical @p radius (at least one logical pixel) centred at logical (@p cx, @p cy).
void datamunge_plot_raster_circle(datamunge_plot_Raster image, double cx, double cy, double radius, datamunge_plot_RGB color) {
  const double s = image.scale;
  draw_circle_device(image, cx * s, cy * s, max_double(radius, 1.0) * s, color);
}

/// @brief Line of logical stroke @p width between logical points, drawn as a run of discs.
void datamunge_plot_raster_line(datamunge_plot_Raster image, double x0, double y0, double x1, double y1, datamunge_plot_RGB color, double width) {
  const double s = image.scale;
  x0 *= s;
  y0 *= s;
  x1 *= s;
  y1 *= s;
  const double dx = x1 - x0;
  const double dy = y1 - y0;
  const int steps = (int)max_double(1.0, ceil(max_double(fabs(dx), fabs(dy))));
  const double radius = max_double(1.0, round(width / 2.0)) * s;
  for (int i = 0; i <= steps; ++i) {
    const double t = (double)i / (double)steps;
    const double px = x0 + dx * t;
    const double py = y0 + dy * t;
    draw_circle_device(image, px, py, radius, color);
  }
}

void datamunge_plot_raster_blit(datamunge_plot_RasterView src, datamunge_plot_Raster dst,
    int canvas_x, int canvas_y, int canvas_w, int canvas_h, double image_zoom, double pan_x, double pan_y) {
  if (src.width == 0 || src.height == 0 || canvas_w <= 0 || canvas_h <= 0) {
    return;
  }

  const double fit_scale =
      min_double((double)canvas_w / (double)src.width,
                 (double)canvas_h / (double)src.height);
  const double scale = max_double(fit_scale * image_zoom, 1e-9);
  const double draw_w = (double)src.width * scale;
  const double draw_h = (double)src.height * scale;
  const double draw_x = canvas_x + ((double)canvas_w - draw_w) * 0.5 + pan_x;
  const double draw_y = canvas_y + ((double)canvas_h - draw_h) * 0.5 + pan_y;

  const int x_begin = max_int(canvas_x, (int)floor(draw_x));
  const int y_begin = max_int(canvas_y, (int)floor(draw_y));
  const int x_end = min_int(canvas_x + canvas_w, (int)ceil(draw_x + draw_w));
  const int y_end = min_int(canvas_y + canvas_h, (int)ceil(draw_y + draw_h));

  for (int y = y_begin; y < y_end; ++y) {
    for (int x = x_begin; x < x_end; ++x) {
      // Sample at pixel centres using four neighboring source pixels.
      const double source_x = ((double)x + 0.5 - draw_x) / scale - 0.5;
      const double source_y = ((double)y + 0.5 - draw_y) / scale - 0.5;
      if (source_x < -0.5 || source_y < -0.5
          || source_x > (double)src.width - 0.5
          || source_y > (double)src.height - 0.5) {
        continue;
      }
      const int x0 = (int)min_double(max_double(floor(source_x), 0.0), (double)src.width - 1.0);
      const int y0 = (int)min_double(max_double(floor(source_y), 0.0), (double)src.height - 1.0);
      const int x1 = min_int(x0 + 1, (int)src.width - 1);
      const int y1 = min_int(y0 + 1, (int)src.height - 1);
      const double tx = unit_double(source_x - floor(source_x));
      const double ty = unit_double(source_y - floor(source_y));
      uint8_t* pixel = pixel_at(dst, x, y);
      if (!pixel) continue;
      const uint8_t* upper_left = src.pixels + ((size_t)y0 * src.width + (size_t)x0) * 3;
      const uint8_t* upper_right = src.pixels + ((size_t)y0 * src.width + (size_t)x1) * 3;
      const uint8_t* lower_left = src.pixels + ((size_t)y1 * src.width + (size_t)x0) * 3;
      const uint8_t* lower_right = src.pixels + ((size_t)y1 * src.width + (size_t)x1) * 3;
      for (size_t channel = 0; channel < 3; ++channel) {
        const double top = upper_left[channel] * (1.0 - tx) + upper_right[channel] * tx;
        const double bottom = lower_left[channel] * (1.0 - tx) + lower_right[channel] * tx;
        pixel[channel] = (uint8_t)lround(top * (1.0 - ty) + bottom * ty);
      }
    }
  }
}

/** @brief Orders edge intersections left to right for the even-odd fill. */
static int compare_crossings(const void* left, const void* right) {
  const double a = *(const double*)left;
  const double b = *(const double*)right;
  return (a > b) - (a < b);
}

datamunge_status datamunge_plot_raster_polygon(datamunge_plot_Raster raster,
    const double* x, const double* y, size_t count, datamunge_plot_RGB color) {
  if (count < 3 || !raster.width || !raster.height || color.alpha <= 0.0) return DATAMUNGE_OK;
  if (count > SIZE_MAX / sizeof(double) / 3)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot polygon scratch storage is too large");
  double* scratch = datamunge_alloc(count * 3 * sizeof(*scratch));
  if (!scratch)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate plot polygon scratch storage");

  double* px = scratch;
  double* py = px + count;
  double* crossings = py + count;
  double ymin = y[0] * raster.scale;
  double ymax = ymin;
  for (size_t i = 0; i < count; ++i) {
    px[i] = x[i] * raster.scale;
    py[i] = y[i] * raster.scale;
    ymin = min_double(ymin, py[i]);
    ymax = max_double(ymax, py[i]);
  }

  const int row_begin = (int)max_double(0.0, floor(ymin));
  const int row_end = (int)min_double((double)raster.height - 1.0, ceil(ymax));
  const double opacity = unit_double(color.alpha);
  for (int row = row_begin; row <= row_end; ++row) {
    const double sample_y = (double)row + 0.5;
    size_t n = 0;
    for (size_t i = 0, j = count - 1; i < count; j = i++) {
      const bool spans = (py[i] <= sample_y && py[j] > sample_y) ||
                         (py[j] <= sample_y && py[i] > sample_y);
      if (spans) crossings[n++] = px[i] + (sample_y - py[i]) / (py[j] - py[i]) * (px[j] - px[i]);
    }
    qsort(crossings, n, sizeof(*crossings), compare_crossings);
    for (size_t k = 0; k + 1 < n; k += 2) {
      const int col_begin = (int)max_double(0.0, ceil(crossings[k] - 0.5));
      const int col_end = (int)min_double((double)raster.width - 1.0, floor(crossings[k + 1] - 0.5));
      uint8_t* line = raster.pixels + (size_t)row * raster.width * 3;
      for (int col = col_begin; col <= col_end; ++col) blend_at(line + (size_t)col * 3, color, opacity);
    }
  }
  datamunge_free(scratch);
  return DATAMUNGE_OK;
}
