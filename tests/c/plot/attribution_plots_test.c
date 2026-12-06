/** @file attribution_plots_test.c
 *  @brief Checks magnitude interpolation, signed overlay colors and native diagram ownership.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/plot/attribution_plots.h>
#include "../check.h"

#include <math.h>
#include <string.h>

int main(void) {
  const double values[] = {-4, 0, 1, 0, 2, 0, 3}, empty[] = {0, 0}, bad[] = {0, NAN};
  datamunge_cvec_f64 map = {values, 4, 2};
  datamunge_plot_AttributionMethod method = {datamunge_text_of("gradient"), &map, 1};
  double scale;
  CHECK_OK(datamunge_plot_attribution_scale(&method, .5, &scale));
  CHECK(scale == 2.5);
  CHECK_OK(datamunge_plot_attribution_scale(&method, 1, &scale));
  CHECK(scale == 4);
  CHECK_STATUS(datamunge_plot_attribution_scale(&method, 0, &scale), DATAMUNGE_INVALID_ARGUMENT);
  map = datamunge_cvec_f64_of(empty, 2);
  CHECK_OK(datamunge_plot_attribution_scale(&method, .5, &scale));
  CHECK(scale == 1);
  map = datamunge_cvec_f64_of(bad, 2);
  CHECK_STATUS(datamunge_plot_attribution_scale(&method, 1, &scale), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "attribution_scale: values must be finite");

  const double intensities[] = {0, 1}, gradients[] = {2, 0};
  const datamunge_cvec_f64 image = datamunge_cvec_f64_of(intensities, 2);
  map = datamunge_cvec_f64_of(gradients, 2);
  datamunge_plot_Diagram* diagram = NULL;
  const datamunge_text caption = datamunge_text_of("caption");
  datamunge_plot_AttributionOverlayOptions options = {
      &caption, 1, .5, datamunge_text_of("Example"), 32, datamunge_text_of("gradient")};
  CHECK_OK(datamunge_plot_attribution_overlays(&image, 1, 1, 2, &method, 1, &options, &diagram));
  char* svg = NULL;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  if (svg) {
    CHECK(strstr(svg, "scale 1; 50.0% clipped") != NULL);
    CHECK(strstr(svg, "fill=\"rgb(204,28,38)\"") != NULL);
    CHECK(strstr(svg, "gradient / scale") != NULL);
    CHECK(strstr(svg, ">caption<") != NULL);
  }
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  CHECK_OK(datamunge_plot_attribution_overlays(&image, 1, 1, 2, &method, 1, NULL, &diagram));
  datamunge_plot_Diagram_free(diagram);
  CHECK_STATUS(datamunge_plot_attribution_overlays(&image, 1, 1, 3, &method, 1, NULL, &diagram), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_attribution_overlays: inputs must be height × width");
  options.max_side = 0;
  CHECK_STATUS(datamunge_plot_attribution_overlays(&image, 1, 1, 2, &method, 1, &options, &diagram), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(diagram == NULL);
  return check_finish();
}
