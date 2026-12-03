/** @file grayscale_images_test.c
 *  @brief Grayscale panels: validation, rounding to 8-bit grays, labels and frames. */
#include <datamunge/plot/grayscale_images.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

#include <math.h>
#include <string.h>

int main(void) {
  const double r0[2] = {0, 127.5}, r1[2] = {255, 3.14159}, bad[2] = {0, 256}, nan_row[2] = {NAN, 1};
  datamunge_cvec_f64 rows[2] = {datamunge_cvec_f64_of(r0, 2), datamunge_cvec_f64_of(r1, 2)};
  datamunge_plot_GrayscaleImagePanel p = {rows, 2, {"Gray", 4}};
  datamunge_plot_Diagram* d = NULL;
  char* svg = NULL;
  size_t n = 0;

  CHECK_STATUS(datamunge_plot_diagram_grayscale_images(&p, 0, false, 0, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gray images: require one or two panels");
  CHECK_STATUS(datamunge_plot_diagram_grayscale_images(&p, 1, false, 3, &d), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "gray images: complete cell cap");

  CHECK_OK(datamunge_plot_diagram_grayscale_images(&p, 1, false, 0, &d));
  CHECK(datamunge_plot_Diagram_unit(d) == 10.0);
  CHECK(datamunge_plot_Diagram_item_count(d) == 1 + 4 + 1); /* title, cells, frame */
  CHECK_OK(datamunge_plot_Diagram_to_svg(d, &svg, &n));
  CHECK_CONTAINS(svg, "fill=\"rgb(128,128,128)\""); /* 127.5 rounds half away from zero */
  CHECK_CONTAINS(svg, "fill=\"rgb(3,3,3)\"");
  CHECK_CONTAINS(svg, "stroke-opacity=\"0.000\"");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(d);

  CHECK_OK(datamunge_plot_diagram_grayscale_images(&p, 1, true, 0, &d));
  CHECK(datamunge_plot_Diagram_unit(d) == 14. * 5 * .7 + 16); /* "3.142" and "127.5" */
  CHECK_OK(datamunge_plot_Diagram_to_svg(d, &svg, &n));
  CHECK_CONTAINS(svg, ">3.142</text>");
  CHECK_CONTAINS(svg, ">127.5</text>");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(d);

  rows[1] = datamunge_cvec_f64_of(bad, 2);
  CHECK_STATUS(datamunge_plot_diagram_grayscale_images(&p, 1, false, 0, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gray images: finite0..255 required");
  rows[1] = datamunge_cvec_f64_of(nan_row, 2);
  CHECK_STATUS(datamunge_plot_diagram_grayscale_images(&p, 1, false, 0, &d), DATAMUNGE_INVALID_ARGUMENT);
  rows[1] = datamunge_cvec_f64_of(r1, 1);
  CHECK_STATUS(datamunge_plot_diagram_grayscale_images(&p, 1, false, 0, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gray images: ragged rows");
  return check_finish();
}
