/** @file accessibility_test.c
 *  @brief Checks simulated palettes and text descriptions from native scenes.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/plot/accessibility.h>
#include "../check.h"

#include <math.h>
#include <string.h>

int main(void) {
  const datamunge_plot_RGB red = {255, 0, 0, .5}, black = {0, 0, 0, 1}, white = {255, 255, 255, 1};
  const datamunge_plot_RGB grey = datamunge_plot_simulate_color_vision(red, DATAMUNGE_PLOT_VISION_GREYSCALE);
  CHECK(grey.r == 127 && grey.g == 127 && grey.b == 127 && grey.alpha == .5);
  CHECK_NEAR(datamunge_plot_color_difference(black, white), 100, 1e-6);
  const datamunge_plot_RGB palette[] = {black, white, red, white, black};
  datamunge_plot_PaletteCheck checks[DATAMUNGE_PLOT_VISION_COUNT];
  CHECK_OK(datamunge_plot_palette_check(palette, 2, checks));
  for (int v = 0; v < DATAMUNGE_PLOT_VISION_COUNT; ++v) {
    CHECK(checks[v].vision == (datamunge_plot_ColorVision)v);
    CHECK_NEAR(checks[v].min_difference, 100, 1e-6);
  }
  CHECK_OK(datamunge_plot_palette_check(palette, 5, checks));
  for (int v = 0; v < DATAMUNGE_PLOT_VISION_COUNT; ++v)
    CHECK(checks[v].first == 0 && checks[v].second == 4 && checks[v].min_difference == 0);
  CHECK_STATUS(datamunge_plot_palette_check(palette, 1, checks), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_plot_RPlot* owner;
  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(owner);
  const double x[] = {1, 3}, y[] = {4, 6};
  CHECK_OK(datamunge_plot_points(&plot, x, 2, y, 2, datamunge_text_of("obs"), red, 3));
  CHECK_OK(datamunge_plot_set_text(&plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("T")));
  CHECK_OK(datamunge_plot_set_text(&plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("input")));
  CHECK_OK(datamunge_plot_set_text(&plot, DATAMUNGE_PLOT_Y_LABEL, (datamunge_text){0}));
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(owner, &scene);
  char* text = NULL;
  size_t size = 0;
  CHECK_OK(datamunge_plot_describe(&scene, &text, &size));
  CHECK_STR(text, "T. x axis \"input\" from 1 to 3; y axis from 4 to 6. Layers: points \"obs\" (2).");
  if (text) CHECK(strlen(text) == size);
  datamunge_free(text);

  const char title[] = {'a', 0, 'b'};
  CHECK_OK(datamunge_plot_set_text(&plot, DATAMUNGE_PLOT_TITLE, datamunge_text_n(title, sizeof(title))));
  for (size_t i = 0; i < 9; ++i)
    CHECK_OK(datamunge_plot_line(&plot, x, 2, y, 2, datamunge_text_of("line"), black, 1));
  CHECK_OK(datamunge_plot_text(&plot, 100, 100, datamunge_text_of("note"), black, 8, .5));
  CHECK_OK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(&plot), 0, 10));
  datamunge_plot_RPlot_view(owner, &scene);
  CHECK_OK(datamunge_plot_describe(&scene, &text, &size));
  if (text) {
    CHECK(size > 3 && !memcmp(text, title, sizeof(title)));
    CHECK(strstr(text + 2, "from 0 to 10; y axis from 4 to 6.") != NULL);
    CHECK(strstr(text + 2, ", and 2 more named; 1 unlabelled layer.") != NULL);
  }
  datamunge_free(text);

  const datamunge_plot_PlotView* panels[] = {&scene, &scene};
  CHECK_OK(datamunge_plot_describe_layout(datamunge_text_of("Grid"), panels, 2, &text, &size));
  if (text) CHECK(!strncmp(text, "Grid. 2 panels. Panel 1: a", 25));
  datamunge_free(text);
  CHECK_OK(datamunge_plot_describe_layout((datamunge_text){0}, NULL, 0, &text, NULL));
  CHECK_STR(text, "0 panels.");
  datamunge_free(text);
  datamunge_plot_RPlot_free(owner);
  return check_finish();
}
