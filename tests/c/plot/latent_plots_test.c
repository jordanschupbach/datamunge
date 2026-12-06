/** @file latent_plots_test.c
 *  @brief Checks strided interpolation, gridded SVG output, and error cleanup.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/plot/latent_plots.h>
#include "../check.h"

int main(void) {
  const double a[] = {1.0, -9.0, 0.0}, b[] = {0.0, 1.0};
  const datamunge_cvec_f64 start = {a, 2, 2}, end = datamunge_cvec_f64_of(b, 2);
  datamunge_mat_f64 codes;
  CHECK_OK(datamunge_plot_interpolate_codes(start, end, 3, true, &codes));
  CHECK(codes.rows == 3 && codes.cols == 2);
  CHECK_NEAR(codes.data[2], sqrt(0.5), 1e-14);
  CHECK_NEAR(codes.data[3], sqrt(0.5), 1e-14);
  datamunge_free(codes.data);
  CHECK_STATUS(datamunge_plot_interpolate_codes(start, end, 1, false, &codes), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(!codes.data && !codes.rows);

  const double ticks[] = {-1.5, 2.0}, row[] = {0.0};
  const double gray[] = {0.1, 0.8}, bad[] = {0, NAN};
  const datamunge_cvec_f64 x = datamunge_cvec_f64_of(ticks, 2), y = datamunge_cvec_f64_of(row, 1);
  datamunge_cvec_f64 images[] = {datamunge_cvec_f64_of(gray, 2), datamunge_cvec_f64_of(gray, 2)};
  const datamunge_text names[] = {{"a", 1}, {"b", 1}};
  const datamunge_text title = {"lattice", 7};
  datamunge_plot_Diagram* diagram;
  CHECK_OK(datamunge_plot_latent_grid(images, 2, 1, 2, x, y, title, names, 2, 4, &diagram));
  char* svg;
  size_t size;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, &size));
  CHECK(size > 0);
  CHECK_CONTAINS(svg, ">−1.5<");
  CHECK_CONTAINS(svg, ">a →<");
  CHECK_CONTAINS(svg, ">lattice<");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  images[1] = datamunge_cvec_f64_of(bad, 2);
  CHECK_STATUS(datamunge_plot_latent_grid(images, 2, 1, 2, x, y, title, names, 2, 4, &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(diagram == NULL);
  CHECK_STR(datamunge_last_error(), "plot_latent_grid: values must be finite");
  return check_finish();
}
