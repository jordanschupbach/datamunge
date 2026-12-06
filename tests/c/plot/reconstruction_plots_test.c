/** @file reconstruction_plots_test.c
 *  @brief Checks reconstruction error, tie order, and the native difference sheet.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/plot/reconstruction_plots.h>
#include "../check.h"

#include <string.h>

int main(void) {
  const double first[] = {0, 0, 1, 0, 0, 0, .5};
  const double second[] = {0, 0, 1, 0, 0};
  const datamunge_cvec_f64 input[] = {{first, 2, 2}, {first + 4, 3, 1}};
  const datamunge_cvec_f64 output[] = {{second, 2, 1}, {second + 2, 3, 1}};
  double errors[2];
  CHECK_OK(datamunge_plot_reconstruction_errors(input, 2, output, 2, errors));
  CHECK(errors[0] == .5);
  CHECK_NEAR(errors[1], 1.25 / 3, 1e-12);
  CHECK_STATUS(datamunge_plot_reconstruction_errors(input, 2, output, 1, errors), DATAMUNGE_INVALID_ARGUMENT);

  const double ties[] = {3, 1, 3, 1, 2};
  const datamunge_cvec_f64 e = datamunge_cvec_f64_of(ties, 5);
  size_t order[5];
  CHECK_OK(datamunge_plot_select_reconstructions(e, 3, DATAMUNGE_PLOT_RECONSTRUCTION_BEST, order));
  CHECK(order[0] == 1 && order[1] == 3 && order[2] == 4);
  CHECK_OK(datamunge_plot_select_reconstructions(e, 3, DATAMUNGE_PLOT_RECONSTRUCTION_WORST, order));
  CHECK(order[0] == 2 && order[1] == 0 && order[2] == 4);
  CHECK_OK(datamunge_plot_select_reconstructions(e, 4, DATAMUNGE_PLOT_RECONSTRUCTION_BEST_AND_WORST, order));
  CHECK(order[0] == 1 && order[1] == 3 && order[2] == 0 && order[3] == 2);

  const datamunge_cvec_f64 images[] = {input[0], {first + 4, 2, 1}};
  const datamunge_cvec_f64 decoded[] = {output[0], {second + 3, 2, 1}};
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_OK(datamunge_plot_reconstructions(images, 2, decoded, 2, 1, 2, NULL, &diagram));
  char* svg = NULL;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  if (svg) {
    CHECK(strstr(svg, "2 samples; mean MSE 0.25") != NULL);
    CHECK(strstr(svg, "captions: MSE; ranks 1–2 of 2") != NULL);
    CHECK(strstr(svg, "scale 0 to 1") != NULL);
    CHECK(strstr(svg, ">rank 2<") != NULL);
  }
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  CHECK_STATUS(datamunge_plot_reconstructions(input, 2, output, 2, 1, 2, NULL, &diagram), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_reconstructions: images must be height × width");
  CHECK(diagram == NULL);
  const datamunge_cvec_f64 short_input[] = {input[0], {first + 4, 1, 1}};
  const datamunge_cvec_f64 short_output[] = {output[0], {second + 3, 1, 1}};
  CHECK_STATUS(datamunge_plot_reconstructions(short_input, 2, short_output, 2, 1, 2, NULL, &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_reconstructions: images must be height × width");
  CHECK(diagram == NULL);
  return check_finish();
}
