/** @file plot_raster_plot_test.c
 *  @brief Exercises the native plot scene renderer, grid tiling and failed output cleanup.
 */
#include "../../../src/datamunge/plot/detail/raster_plot.h"

#include "../check.h"

#include <datamunge/base/alloc.h>

#include <stdlib.h>

/** @brief Builds a read-only view of an owned raster. */
static datamunge_plot_RasterView view(datamunge_plot_Raster raster) {
  return (datamunge_plot_RasterView){raster.pixels, raster.width * raster.height * 3,
      raster.width, raster.height, raster.scale};
}

/** @brief Allocation failpoint and running count of outstanding resources. */
typedef struct Failpoint {
  size_t next; /**< Counts down to the allocation that should fail. */
  size_t live; /**< Number of live tracked allocations. */
} Failpoint;

/** @brief Tracks allocation, except at the selected failpoint. */
static void* test_alloc(size_t size, void* data) {
  Failpoint* f = data;
  if (f->next && --f->next == 0) return NULL;
  void* result = malloc(size);
  if (result) ++f->live;
  return result;
}

/** @brief Tracks reallocation, except at the selected failpoint. */
static void* test_realloc(void* p, size_t size, void* data) {
  Failpoint* f = data;
  if (!p) return test_alloc(size, data);
  if (f->next && --f->next == 0) return NULL;
  return realloc(p, size);
}

/** @brief Releases one tracked allocation. */
static void test_free(void* p, void* data) {
  Failpoint* f = data;
  --f->live;
  free(p);
}

int main(void) {
  datamunge_plot_PlotSettings settings = DATAMUNGE_PLOT_PLOT_SETTINGS_INIT;
  settings.width = 180;
  settings.height = 160;
  settings.hide_axes = true;
  settings.has_margins = true;
  settings.margin_left = settings.margin_right = settings.margin_top = settings.margin_bottom = 10;

  const double x[] = {-1, 3}, y[] = {2, 6};
  datamunge_plot_DataSeriesView series = datamunge_plot_DataSeriesView_default();
  series.kind = DATAMUNGE_PLOT_KIND_SCATTER;
  series.marker_shape = DATAMUNGE_PLOT_MARKER_SQUARE;
  series.x = x;
  series.nx = 2;
  series.y = y;
  series.ny = 2;
  datamunge_plot_PlotView plot = {.settings = &settings, .series = &series, .n_series = 1};

  datamunge_plot_RenderBounds extent;
  CHECK_OK(datamunge_plot_render_bounds(&plot, &extent));
  CHECK_NEAR(extent.x_min, -1.2, 1e-14);
  CHECK_NEAR(extent.x_max, 3.2, 1e-14);
  CHECK_NEAR(extent.y_min, 1.6, 1e-14);
  CHECK_NEAR(extent.y_max, 6.4, 1e-14);
  datamunge_plot_RenderLayout layout;
  CHECK_OK(datamunge_plot_compute_layout(&plot, extent, &layout));
  CHECK(layout.plot_w == 160 && layout.plot_h == 140);

  const datamunge_text labels[] = {datamunge_text_of("left"), datamunge_text_of("right")};
  plot.x_tick_labels = labels;
  plot.n_x_tick_labels = 2;
  const double positions[] = {extent.x_min, extent.x_max};
  plot.x_tick_positions = positions;
  plot.n_x_tick_positions = 2;
  datamunge_plot_RenderTicks ticks;
  datamunge_plot_render_ticks(&plot, layout, true, &ticks);
  CHECK(ticks.labels == labels && ticks.count == 2);
  CHECK(datamunge_plot_render_tick_at(&ticks, layout, true, 0).pixel == 10);
  CHECK(datamunge_plot_render_tick_at(&ticks, layout, true, 1).pixel == 170);

  datamunge_plot_Raster image;
  CHECK_OK(datamunge_plot_raster_plot(&plot, NULL, 1.5, &image));
  CHECK(image.width == 270 && image.height == 240 && image.scale == 1.5);
  CHECK(image.pixels != NULL);
  CHECK(image.pixels[0] == 255);
  CHECK(image.pixels[(208 * image.width + 26) * 3] == 31);

  datamunge_plot_RasterGrid grid = {1, 2, 380, 180, 1.5, datamunge_text_of("Two panels"), 40};
  const datamunge_plot_PlotView* scenes[] = {&plot, &plot};
  const datamunge_plot_RasterView views[] = {view(image), view(image)};
  datamunge_plot_Raster direct, tiled;
  CHECK_OK(datamunge_plot_raster_grid(grid, scenes, NULL, 2, &direct));
  CHECK_OK(datamunge_plot_raster_tile(grid, views, 2, &tiled));
  CHECK(view(direct).size == view(tiled).size);
  CHECK(!memcmp(direct.pixels, tiled.pixels, view(direct).size));
  datamunge_free(direct.pixels);
  datamunge_free(tiled.pixels);
  datamunge_free(image.pixels);

  CHECK_STATUS(datamunge_plot_raster_grid(grid, scenes, NULL, 3, &direct), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(direct.pixels == NULL);
  plot.n_series = 0;
  CHECK_STATUS(datamunge_plot_raster_plot(&plot, NULL, 1, &image), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "Plot::save: plot has no series");
  CHECK(image.pixels == NULL);
  CHECK_STATUS(datamunge_plot_raster_grid(grid, scenes, NULL, 2, &direct), DATAMUNGE_RUNTIME_ERROR);
  CHECK(direct.pixels == NULL);

  plot.n_series = 1;
  for (size_t n = 1; n <= 3; ++n) {
    Failpoint f = {n, 0};
    const datamunge_allocator allocator = {test_alloc, test_realloc, test_free, &f};
    datamunge_set_allocator(&allocator);
    const datamunge_status status = datamunge_plot_raster_plot(&plot, NULL, 1, &image);
    datamunge_set_allocator(NULL);
    CHECK(status == DATAMUNGE_NO_MEMORY && image.pixels == NULL);
    CHECK(f.live == 0);
  }
  grid.title = datamunge_text_of(NULL);
  for (size_t n = 1; n <= 7; ++n) {
    Failpoint f = {n, 0};
    const datamunge_allocator allocator = {test_alloc, test_realloc, test_free, &f};
    datamunge_set_allocator(&allocator);
    const datamunge_status status = datamunge_plot_raster_grid(grid, scenes, NULL, 2, &image);
    datamunge_set_allocator(NULL);
    CHECK(status == DATAMUNGE_NO_MEMORY && image.pixels == NULL);
    CHECK(f.live == 0);
  }
  return check_finish();
}
