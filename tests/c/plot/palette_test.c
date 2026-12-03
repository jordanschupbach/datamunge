/** @file palette_test.c
 *  @brief The class palette and per-class marker encodings. */
#include <datamunge/plot/palette.h>

#include "../check.h"

int main(void) {
  const datamunge_plot_RGB* p = NULL;
  CHECK(datamunge_plot_class_palette(&p) == 6);
  CHECK(p[1].r == 220 && p[1].g == 38 && p[1].b == 38 && p[1].alpha == 1.0);
  CHECK(p[4].r == 219 && p[4].g == 39 && p[4].b == 119);
  const datamunge_plot_RGB c = datamunge_plot_class_color(6);
  CHECK(c.r == 37 && c.g == 99 && c.b == 235);
  CHECK(datamunge_plot_class_marker_size(0) == 3.5 && datamunge_plot_class_marker_size(4) == 4.5 &&
        datamunge_plot_class_marker_size(5) == 5.5);
  CHECK(datamunge_plot_class_marker(1) == DATAMUNGE_PLOT_MARKER_TRIANGLE);
  CHECK(datamunge_plot_class_marker(2) == DATAMUNGE_PLOT_MARKER_SQUARE);
  CHECK(datamunge_plot_class_marker(9) == DATAMUNGE_PLOT_MARKER_CROSS);
  CHECK(datamunge_plot_class_marker(10) == DATAMUNGE_PLOT_MARKER_CIRCLE);
  return check_finish();
}
