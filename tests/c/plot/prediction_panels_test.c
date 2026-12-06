/** @file prediction_panels_test.c
 *  @brief Tests max-shifted softmax, stable ranking, and native top-k image panels.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/plot/prediction_panels.h>
#include "../check.h"

#include <math.h>
#include <string.h>

int main(void) {
  const double scores[] = {1000, 1010, 0, 0, 0, 0};
  const datamunge_cvec_f64 logits[] = {{scores, 2, 1}, {scores + 2, 2, 2}};
  double probabilities[6] = {0};
  const datamunge_vec_f64 output[] = {{probabilities, 2, 2}, {probabilities + 3, 2, 2}};
  CHECK_OK(datamunge_plot_class_probabilities(logits, 2, output));
  CHECK_NEAR(probabilities[0] + probabilities[2], 1, 1e-12);
  CHECK_NEAR(probabilities[0], 1 / (1 + exp(10)), 1e-12);
  CHECK(probabilities[3] == .5 && probabilities[5] == .5);
  CHECK_STATUS(datamunge_plot_class_probabilities(logits, 0, output), DATAMUNGE_INVALID_ARGUMENT);

  const double ties[] = {.7, .7, NAN, -1, .9};
  size_t rank[5];
  CHECK_OK(datamunge_plot_top_k_classes(datamunge_cvec_f64_of(ties, 5), 8, rank));
  CHECK(rank[0] == 4 && rank[1] == 0 && rank[2] == 1 && rank[3] == 3 && rank[4] == 2);
  CHECK_OK(datamunge_plot_top_k_classes((datamunge_cvec_f64){0}, 1, NULL));

  const double values[] = {.9,.1, .1,.9, .2,.8, .5,.5};
  const datamunge_cvec_f64 predictions[] = {{values, 2, 1}, {values + 2, 2, 1}, {values + 4, 2, 1}, {values + 6, 2, 1}};
  const int truth[] = {0, 0, 0, 1};
  size_t selected;
  CHECK_OK(datamunge_plot_select_predictions(predictions, 4, truth, 4, 5,
      DATAMUNGE_PLOT_PREDICTION_MOST_CONFUSED, rank, &selected));
  CHECK(selected == 3 && rank[0] == 1 && rank[1] == 2 && rank[2] == 3);
  CHECK_OK(datamunge_plot_select_predictions(predictions, 4, truth, 4, 3,
      DATAMUNGE_PLOT_PREDICTION_LEAST_CONFIDENT, rank, &selected));
  CHECK(selected == 3 && rank[0] == 3 && rank[1] == 2 && rank[2] == 0);
  CHECK_OK(datamunge_plot_select_predictions(predictions, 4, truth, 4, 2,
      DATAMUNGE_PLOT_PREDICTION_FIRST, rank, &selected));
  CHECK(selected == 2 && rank[0] == 0 && rank[1] == 1);

  const double pixel = .5, color[] = {1, .5, 0};
  const datamunge_plot_SheetImage images[] = {{1, 1, 1, &pixel, 1, {0}}, {1, 1, 3, color, 3, {0}},
      {1, 1, 1, &pixel, 1, {0}}, {1, 1, 1, &pixel, 1, {0}}};
  const datamunge_text names[] = {datamunge_text_of("red"), datamunge_text_of("blue")};
  const datamunge_plot_TopKPanelOptions options = {names, 2, 2, 1, 1, DATAMUNGE_PLOT_PREDICTION_MOST_CONFUSED,
      datamunge_text_of("classification"), 0, 1, 32};
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_OK(datamunge_plot_top_k_predictions(images, 4, predictions, 4, truth, 4, &options, &diagram));
  char* svg = NULL;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  if (svg) {
    CHECK(strstr(svg, "top-1 25%, top-2 100% of 4") != NULL);
    CHECK(strstr(svg, "red (missed)") != NULL);
    CHECK(strstr(svg, "fill=\"rgb(255,132,0)\"") != NULL);
  }
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  CHECK_STATUS(datamunge_plot_top_k_predictions(images, 3, predictions, 4, truth, 4, &options, &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_top_k_predictions: one image per example");
  return check_finish();
}
