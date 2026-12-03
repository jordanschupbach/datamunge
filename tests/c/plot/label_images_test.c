/** @file label_images_test.c
 *  @brief Label and value grids: validation, caps, colours and printed IDs. */
#include <datamunge/plot/label_images.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

#include <limits.h>
#include <stdint.h>
#include <string.h>

static int count(const char* s, const char* needle) {
  int n = 0;
  for (const char* p = strstr(s, needle); p; p = strstr(p + 1, needle)) ++n;
  return n;
}

int main(void) {
  const int r0[2] = {1, 0}, r1[2] = {0, 2}, neg[2] = {-1, 9}, ragged[1] = {3};
  datamunge_cvec_i32 rows[2] = {datamunge_cvec_i32_of(r0, 2), datamunge_cvec_i32_of(r1, 2)};
  datamunge_plot_LabelImagePanel p = {rows, 2, {"Labels", 6}};
  datamunge_plot_LabelImagePanel two[2] = {p, p};
  datamunge_plot_Diagram* d = NULL;
  char* svg = NULL;
  size_t n = 0;

  CHECK_STATUS(datamunge_plot_diagram_label_images(&p, 0, true, 0, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "label grids: require one or two panels");
  CHECK_STATUS(datamunge_plot_diagram_value_images(&p, 3, true, 0, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "value grids: require one or two panels");
  CHECK_STATUS(datamunge_plot_diagram_label_images(two, 2, true, 7, &d), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "label grids: complete cell cap");

  CHECK_OK(datamunge_plot_diagram_label_images(&p, 1, true, 10000, &d));
  CHECK(datamunge_plot_Diagram_item_count(d) == 1 + 4 + 4); /* title, cells, labels */
  CHECK(datamunge_plot_Diagram_unit(d) == 52.0);
  CHECK_OK(datamunge_plot_Diagram_to_svg(d, &svg, &n));
  CHECK_CONTAINS(svg, "fill=\"rgb(254,202,202)\""); /* ID 1: first colour */
  CHECK_CONTAINS(svg, "fill=\"rgb(191,219,254)\""); /* ID 2: second colour */
  CHECK(count(svg, "fill=\"rgb(255,255,255)\" fill-opacity=\"1.000\"") == 2); /* background zeros */
  CHECK_CONTAINS(svg, ">2</text>");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(d);

  CHECK_OK(datamunge_plot_diagram_label_images(two, 2, false, 0, &d));
  CHECK(datamunge_plot_Diagram_item_count(d) == 2 * (1 + 4));
  datamunge_plot_Diagram_free(d);

  rows[1] = datamunge_cvec_i32_of(neg, 2);
  CHECK_STATUS(datamunge_plot_diagram_label_images(&p, 1, true, 0, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "label grids: negative label");
  /* values: sorted categories -1 < 1 < 9 */
  CHECK_OK(datamunge_plot_diagram_value_images(&p, 1, true, 0, &d));
  CHECK_OK(datamunge_plot_Diagram_to_svg(d, &svg, &n));
  CHECK_CONTAINS(svg, ">-1</text>");
  CHECK_CONTAINS(svg, "fill=\"rgb(187,247,208)\""); /* 9 is the third category */
  datamunge_free(svg);
  datamunge_plot_Diagram_free(d);
  rows[1] = datamunge_cvec_i32_of(ragged, 1);
  CHECK_STATUS(datamunge_plot_diagram_value_images(&p, 1, true, 0, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "label grids: ragged rows");
  {
    const int wide[1] = {INT_MIN};
    rows[0] = datamunge_cvec_i32_of(wide, 1);
    p.n_rows = 1;
    CHECK_OK(datamunge_plot_diagram_value_images(&p, 1, true, 0, &d));
    CHECK(datamunge_plot_Diagram_unit(d) == 14. * 11 * .7 + 16); /* "-2147483648" */
    datamunge_plot_Diagram_free(d);
  }
  p.n_rows = 0;
  CHECK_OK(datamunge_plot_diagram_label_images(&p, 1, true, 0, &d)); /* an empty grid is valid */
  CHECK(datamunge_plot_Diagram_item_count(d) == 1);
  datamunge_plot_Diagram_free(d);
  return check_finish();
}
