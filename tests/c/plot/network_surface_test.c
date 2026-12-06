/** @file network_surface_test.c
 *  @brief Checks clipping, strided inputs, callback order and plot layers.
 */
#include <datamunge/plot/network_surface.h>
#include "../check.h"

#include <stdint.h>

/** @brief Tracks visits in grid-major and then observation order. */
typedef struct Samples {
  size_t count; /**< Number of visits. */
  size_t fail; /**< One-based visit to fail, or zero. */
  double x[6]; /**< Recorded first coordinates. */
  double y[6]; /**< Recorded second coordinates. */
} Samples;

/** @brief Records a visit and classifies points to the right of x = 2. */
static double predict(void* user, double x, double y, datamunge_status* status) {
  Samples* samples = user;
  if (samples->count < 6) {
    samples->x[samples->count] = x;
    samples->y[samples->count] = y;
  }
  if (++samples->count == samples->fail)
    *status = datamunge_error(DATAMUNGE_LOGIC_ERROR, "predictor fixture");
  return x > 2 ? 1 : 0;
}

int main(void) {
  const double box[4] = {0, 1, 0, 1};
  double segment[4];
  CHECK(datamunge_plot_clip_line_to_box(1, 0, -0.5, box, segment));
  CHECK(segment[0] == 0.5 && segment[1] == 0 && segment[2] == 0.5 && segment[3] == 1);
  CHECK(datamunge_plot_clip_line_to_box(1, -1, 0, box, segment));
  CHECK(segment[0] == 0 && segment[1] == 0 && segment[2] == 1 && segment[3] == 1);
  CHECK(!datamunge_plot_clip_line_to_box(1, 1, 0, box, segment));

  const double xy[] = {1, 0, 3, 1}, weights[] = {1, 1}, zero[] = {0, 0}, bias[] = {0, -10};
  const datamunge_cvec_f64 x = {xy, 2, 2}, y = {xy + 1, 2, 2};
  const int labels[] = {0, 1}, invalid[] = {0, 2};
  const datamunge_plot_FirstLayerView layer = {datamunge_cvec_f64_of(weights, 2), datamunge_cvec_f64_of(zero, 2),
      datamunge_cvec_f64_of(bias, 2), {2, 0}, {0.5, 1}};
  datamunge_plot_NetworkSurfaceOptions options = {
      .title = datamunge_text_of("Surface"), .class_names = {datamunge_text_of("Blue"), datamunge_text_of("Orange")},
      .grid = 2};
  datamunge_plot_RPlot* owned;
  CHECK_OK(datamunge_plot_RPlot_create(&owned));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(owned);
  Samples samples = {.fail = 3};
  CHECK_STATUS(datamunge_plot_network_surface(&plot, x, y, labels, 2, predict, &samples, &layer, &options),
      DATAMUNGE_LOGIC_ERROR);
  CHECK(samples.count == 3);
  CHECK_STR(datamunge_last_error(), "predictor fixture");
  samples = (Samples){0};
  CHECK_STATUS(datamunge_plot_network_surface(&plot, x, y, invalid, 2, predict, &samples, &layer, &options),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(samples.count == 5);
  CHECK_STR(datamunge_last_error(), "plot_network_surface: labels must be 0 or 1");
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(owned, &scene);
  CHECK(scene.n_series == 0);
  options.grid = SIZE_MAX;
  CHECK_STATUS(datamunge_plot_network_surface(&plot, x, y, labels, 2, predict, &samples, &layer, &options),
      DATAMUNGE_LENGTH_ERROR);
  options.grid = 2;
  samples = (Samples){0};
  CHECK_OK(datamunge_plot_network_surface(&plot, x, y, labels, 2, predict, &samples, &layer, &options));
  const double expected_x[] = {1, 1, 3, 3, 1, 3}, expected_y[] = {0, 1, 0, 1, 0, 1};
  CHECK(samples.count == 6);
  for (size_t i = 0; i < 6; ++i)
    CHECK(samples.x[i] == expected_x[i] && samples.y[i] == expected_y[i]);
  datamunge_plot_RPlot_view(owned, &scene);
  CHECK_STR(scene.subtitle.data, "2 hidden units, 1 crosses the plot; training accuracy 100%");
  CHECK(scene.n_series >= 4);
  if (scene.n_series >= 4) {
    const datamunge_plot_DataSeriesView* layers = scene.series + scene.n_series - 4;
    CHECK(layers[0].kind == DATAMUNGE_PLOT_KIND_SEGMENT);
    CHECK(layers[1].kind == DATAMUNGE_PLOT_KIND_LINE && layers[1].x[0] == 2 && layers[1].x[1] == 2);
    CHECK(layers[2].kind == DATAMUNGE_PLOT_KIND_SCATTER && layers[2].nx == 1 && layers[2].x[0] == 1);
    CHECK(layers[3].kind == DATAMUNGE_PLOT_KIND_SCATTER && layers[3].nx == 1 && layers[3].x[0] == 3);
  }
  datamunge_plot_RPlot_free(owned);
  return check_finish();
}
