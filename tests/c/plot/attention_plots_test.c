/** @file attention_plots_test.c
 *  @brief Checks the native attention layout, row entropy and patch expansion.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/plot/attention_plots.h>
#include <datamunge/plot/heatmap.h>
#include "../check.h"

#include <fenv.h>

int main(void) {
  const double weights[] = {1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0};
  double h;
  CHECK_OK(datamunge_plot_attention_entropy(weights, 12, 4, &h));
  CHECK(h == 1);
  CHECK_STATUS(datamunge_plot_attention_entropy(weights, 12, 5, &h), DATAMUNGE_INVALID_ARGUMENT);

  const double patches[] = {1, 2, 3, 4};
  double* pixels = NULL;
  CHECK_OK(datamunge_plot_expand_patch_map(patches, 4, 2, 2, 4, 6, &pixels));
  if (pixels) {
    for (size_t y = 0; y < 4; ++y)
      for (size_t x = 0; x < 6; ++x)
        CHECK(pixels[y * 6 + x] == patches[(y / 2) * 2 + x / 3]);
  }
  datamunge_free(pixels);
  CHECK_STATUS(datamunge_plot_expand_patch_map(patches, 4, 2, 2, 4, 5, &pixels), DATAMUNGE_INVALID_ARGUMENT);

  const double first[] = {.25, .75, .9, .1}, second[] = {.5, .5, 1, 0};
  datamunge_plot_AttentionHead heads[] = {{datamunge_text_of("first"), first, 4},
                                         {datamunge_text_of("second"), second, 4}};
  datamunge_plot_RPlot* plots[2];
  CHECK_OK(datamunge_plot_RPlot_create(&plots[0]));
  CHECK_OK(datamunge_plot_RPlot_create(&plots[1]));
  datamunge_plot_PlotBuilder builders[] = {datamunge_plot_RPlot_builder(plots[0]), datamunge_plot_RPlot_builder(plots[1])};
  const datamunge_text labels[] = {datamunge_text_of("q0"), datamunge_text_of("q1")};
  const datamunge_plot_AttentionHeadsOptions options = {.query_labels = labels, .n_query_labels = 2, .columns = 1};
  size_t rows, cols;
  heads[1].n_weights = 3;
  CHECK_STATUS(datamunge_plot_attention_heads(heads, 2, 2, 2, &options, builders, &rows, &cols),
      DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(plots[0], &scene);
  CHECK(scene.n_series == 0);
  heads[1].n_weights = 4;
  const int original = fegetround();
  const bool upward = original >= 0 && fesetround(FE_UPWARD) == 0;
  char max_text[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], subtitle[sizeof(max_text) + 32];
  datamunge_plot_format_value(.9, 3, max_text, sizeof(max_text));
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "entropy 0.64 bits; max %s", max_text);
  CHECK_OK(datamunge_plot_attention_heads(heads, 2, 2, 2, &options, builders, &rows, &cols));
  if (upward) {
    CHECK(fegetround() == FE_UPWARD);
    CHECK(fesetround(original) == 0);
  }
  CHECK(rows == 2 && cols == 1);
  datamunge_plot_RPlot_view(plots[0], &scene);
  CHECK_STR(scene.subtitle.data, subtitle);
  CHECK_STR(scene.title.data, "first");
  CHECK(scene.n_x_tick_labels == 2 && scene.n_y_tick_labels == 2);
  if (scene.n_y_tick_labels == 2) {
    CHECK_STR(scene.y_tick_labels[0].data, "q1");
    CHECK_STR(scene.y_tick_labels[1].data, "q0");
  }
  const size_t first_layers = scene.n_series;
  datamunge_plot_RPlot_view(plots[1], &scene);
  CHECK(scene.n_series > first_layers);
  for (size_t i = 0; i < 2; ++i) datamunge_plot_RPlot_free(plots[i]);
  return check_finish();
}
