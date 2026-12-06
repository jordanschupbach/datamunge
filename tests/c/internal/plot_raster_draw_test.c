/** @file plot_raster_draw_test.c
 *  @brief Checks pixel locations, compositing, clipping and resampling in the native plot raster.
 */
#include "../../../src/datamunge/plot/detail/raster_draw.h"

#include "../check.h"

#include <datamunge/base/alloc.h>

/** @brief Accesses the red channel of a test pixel. */
static uint8_t red(datamunge_plot_Raster raster, size_t x, size_t y) {
  return raster.pixels[(y * raster.width + x) * 3];
}

/** @brief Simulates failure to allocate polygon scratch memory. */
static void* fail_alloc(size_t bytes, void* data) {
  (void)bytes;
  (void)data;
  return NULL;
}

/** @brief Simulates failure to resize storage. */
static void* fail_realloc(void* ptr, size_t bytes, void* data) {
  (void)ptr;
  return fail_alloc(bytes, data);
}

/** @brief Required allocator callback. The failing allocator returns no storage. */
static void fail_free(void* ptr, void* data) {
  (void)ptr;
  (void)data;
}

int main(void) {
  uint8_t pixels[4 * 4 * 3];
  const datamunge_plot_RGB black = {0, 0, 0, 1};
  const datamunge_plot_RGB color = {200, 300, -3, 1};
  const datamunge_plot_Raster raster = {pixels, 4, 4, 1};
  const datamunge_plot_Raster scaled = {pixels, 4, 4, 1.5};

  datamunge_plot_raster_fill(raster, color);
  CHECK(pixels[0] == 200 && pixels[1] == 255 && pixels[2] == 0);
  CHECK(pixels[45] == 200 && pixels[46] == 255 && pixels[47] == 0);
  datamunge_plot_raster_blend_pixel(raster, 0, 0, black, 0.5);
  CHECK(pixels[0] == 100 && pixels[1] == 128 && pixels[2] == 0);
  datamunge_plot_raster_blend_pixel(raster, -1, 0, black, 1.0);
  datamunge_plot_raster_blend_pixel(raster, 4, 0, black, 1.0);
  CHECK(red(raster, 0, 0) == 100 && red(raster, 0, 1) == 200);

  int first, last;
  datamunge_plot_raster_device_span(1.5, -1, 1, &first, &last);
  CHECK(first == -2 && last == 2);
  datamunge_plot_raster_fill(raster, black);
  datamunge_plot_raster_rect(scaled, 1, 1, -1, 0, color, 0.5);
  CHECK(red(raster, 0, 0) == 100 && red(raster, 2, 2) == 100);
  CHECK(red(raster, 3, 0) == 0 && red(raster, 2, 3) == 0);

  datamunge_plot_raster_fill(raster, black);
  datamunge_plot_raster_circle(raster, 1.5, 1.5, 0.5, color);
  CHECK(red(raster, 1, 1) == 200 && red(raster, 3, 3) == 0);
  CHECK(red(raster, 1, 0) > 0 && red(raster, 1, 0) < 200);
  datamunge_plot_raster_fill(raster, black);
  datamunge_plot_raster_line(raster, 0.5, 1.5, 3.5, 1.5, color, 1);
  CHECK(red(raster, 0, 1) == 200 && red(raster, 3, 1) == 200);
  CHECK(red(raster, 0, 3) == 0 && red(raster, 3, 3) == 0);

  const double x[] = {-1, 2.7, 2.7, -1};
  const double y[] = {1, 1, 3, 3};
  const datamunge_plot_RGB translucent = {200, 0, 0, 0.5};
  datamunge_plot_raster_fill(raster, black);
  CHECK_OK(datamunge_plot_raster_polygon(raster, x, y, 4, translucent));
  CHECK(red(raster, 0, 1) == 100 && red(raster, 2, 2) == 100);
  CHECK(red(raster, 3, 2) == 0 && red(raster, 0, 3) == 0);
  CHECK_OK(datamunge_plot_raster_polygon(raster, NULL, NULL, 0, color));
  CHECK_STATUS(datamunge_plot_raster_polygon(raster, NULL, NULL, SIZE_MAX, color), DATAMUNGE_LENGTH_ERROR);

  uint8_t before[sizeof(pixels)];
  memcpy(before, pixels, sizeof(pixels));
  const datamunge_allocator allocator = {fail_alloc, fail_realloc, fail_free, NULL};
  datamunge_set_allocator(&allocator);
  const datamunge_status status = datamunge_plot_raster_polygon(raster, x, y, 4, color);
  datamunge_set_allocator(NULL);
  CHECK(status == DATAMUNGE_NO_MEMORY);
  CHECK(!memcmp(before, pixels, sizeof(pixels)));

  const uint8_t source[] = {0, 0, 0, 200, 200, 200};
  const datamunge_plot_RasterView view = {source, sizeof(source), 2, 1, 1};
  datamunge_plot_raster_blit(view, raster, 0, 0, 4, 2, 1, 0, 0);
  for (size_t row = 0; row < 2; ++row) {
    CHECK(red(raster, 0, row) == 150);
    CHECK(red(raster, 1, row) == 50);
    CHECK(red(raster, 2, row) == 150);
    CHECK(red(raster, 3, row) == 200);
  }
  CHECK(red(raster, 0, 2) == 100);
  return check_finish();
}
