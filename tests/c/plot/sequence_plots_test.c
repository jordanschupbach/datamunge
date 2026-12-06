/** @file sequence_plots_test.c
 *  @brief Checks stable token losses, unequal sequences and attention panel geometry.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/plot/sequence_plots.h>
#include "../check.h"

#include <fenv.h>
#include <math.h>
#include <string.h>

/** @brief Searches an SVG export after any embedded NUL in its token text. */
static bool contains(const char* bytes, size_t size, const char* needle) {
  const size_t n = strlen(needle);
  for (size_t i = 0; n <= size - i; ++i)
    if (!memcmp(bytes + i, needle, n)) return true;
  return false;
}

int main(void) {
  const double logits[] = {0, 9, log(3), 9, 1000, 0};
  const datamunge_cvec_f64 scores[] = {{logits, 2, 2}, {logits + 4, 2, 1}};
  const int targets[] = {1, 1}, invalid[] = {1, 2};
  double losses[2];
  CHECK_OK(datamunge_plot_token_losses(scores, 2, targets, 2, losses));
  CHECK_NEAR(losses[0], log(4.0 / 3.0), 1e-12);
  CHECK(losses[1] == 1000);
  CHECK_STATUS(datamunge_plot_token_losses(scores, 2, invalid, 2, losses), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "token_losses: target out of range");
  CHECK_OK(datamunge_plot_token_losses(NULL, 0, NULL, 0, NULL));

  const datamunge_text word[] = {datamunge_text_of("red"), datamunge_text_of("blue")};
  const char embedded[] = {'a', 0, 'b'};
  const char other[] = {'a', 0, 'c'};
  const datamunge_text binary_a = datamunge_text_n(embedded, sizeof(embedded));
  const datamunge_text binary_b = datamunge_text_n(other, sizeof(other));
  const datamunge_plot_TokenSequences examples[] = {
      {{word, 2}, {word, 2}, {word, 1}, datamunge_text_of("short")},
      {{word, 1}, {word, 1}, {word, 1}, datamunge_text_of("exact")},
      {{NULL, 0}, {&binary_a, 1}, {&binary_b, 1}, datamunge_text_of("embedded")}};
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_OK(datamunge_plot_token_comparison(examples, 3, datamunge_text_of("tokens"), &diagram));
  char* svg = NULL;
  size_t svg_size = 0;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, &svg_size));
  if (svg) {
    CHECK(contains(svg, svg_size, "1/2 right"));
    CHECK(contains(svg, svg_size, "0/1 right"));
    CHECK(contains(svg, svg_size, "tokens right 50%, exact 33.3%"));
  }
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);

  const double values[] = {.1, .9, .6, .4};
  const datamunge_cvec_f64 weights[] = {{values, 2, 1}, {values + 2, 2, 1}};
  const int expected[] = {1, 0}, skip[] = {-1, -1};
  double mean;
  CHECK_OK(datamunge_plot_alignment_on_expected(weights, 2, expected, 2, &mean));
  CHECK(mean == .75);
  CHECK_OK(datamunge_plot_alignment_on_expected(weights, 2, skip, 2, &mean));
  CHECK(isnan(mean));
  CHECK_STATUS(datamunge_plot_alignment_on_expected(weights, 2, invalid, 2, &mean), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_plot_RPlot* left;
  datamunge_plot_RPlot* right;
  CHECK_OK(datamunge_plot_RPlot_create(&left));
  CHECK_OK(datamunge_plot_RPlot_create(&right));
  datamunge_plot_PlotBuilder a = datamunge_plot_RPlot_builder(left), b = datamunge_plot_RPlot_builder(right);
  const datamunge_plot_TokenList axis = {word, 2};
  const bool hit[] = {true, false};
  const double plotted_losses[] = {.25, .5};
  const int rounding = fegetround();
  const bool upward = rounding >= 0 && fesetround(FE_UPWARD) == 0;
  CHECK_OK(datamunge_plot_alignment_and_loss(&a, &b, weights, 2, axis, axis, plotted_losses, hit, expected, 2));
  if (upward) {
    CHECK(fegetround() == FE_UPWARD);
    CHECK(fesetround(rounding) == 0);
  }
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(left, &view);
  CHECK_STR(view.subtitle.data, "75.0% of attention on the expected input");
  CHECK(view.n_series == 10);
  CHECK(view.n_y_tick_positions == 2 && view.y_tick_positions[0] == 1 && view.y_tick_positions[1] == 0);
  if (view.n_series == 10) CHECK_STR(view.series[8].label.data, "expected");
  datamunge_plot_RPlot_view(right, &view);
  CHECK_STR(view.subtitle.data, "1/2 right; mean loss 0.375 nats");
  CHECK(view.n_series == 2);
  if (view.n_series == 2) CHECK(view.series[0].x[0] == 0 && view.series[1].x[0] == 1);
  datamunge_plot_RPlot_free(left);
  datamunge_plot_RPlot_free(right);
  return check_finish();
}
