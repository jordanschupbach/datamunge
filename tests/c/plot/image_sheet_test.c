/** @file image_sheet_test.c
 *  @brief Image sheets: pooling, validation, colour mapping and merged raster runs. */
#include <datamunge/plot/image_sheet.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

#include <math.h>
#include <string.h>

static int count(const char* s, const char* needle) {
  int n = 0;
  for (const char* p = strstr(s, needle); p; p = strstr(p + 1, needle)) ++n;
  return n;
}

int main(void) {
  const double flat[16] = {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
  const double ramp[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  datamunge_plot_SheetImage im = {4, 4, 1, flat, 16, {"c0", 2}};
  size_t h = 0, w = 0;
  double* v = NULL;
  datamunge_plot_Diagram* d = NULL;
  char* svg = NULL;
  size_t n = 0;
  datamunge_plot_ImageSheetOptions o = datamunge_plot_ImageSheetOptions_default();
  CHECK(o.columns == 8 && o.tile == 1.0 && o.max_side == 32 && o.label_width == 2.6 && o.levels == 32);

  /* pooling: blocks of ceil(side / max_side); edge blocks average what they cover */
  CHECK_OK(datamunge_plot_pool_image(&im, 2, &h, &w, &v));
  CHECK(h == 2 && w == 2 && v[0] == 2 && v[3] == 2);
  datamunge_free(v);
  im.height = im.width = 3;
  im.values = ramp;
  im.n_values = 9;
  CHECK_OK(datamunge_plot_pool_image(&im, 2, &h, &w, &v));
  CHECK(h == 2 && w == 2);
  CHECK(v[0] == 3 && v[1] == 4.5 && v[2] == 7.5 && v[3] == 9);
  datamunge_free(v);
  CHECK_OK(datamunge_plot_pool_image(&im, 3, &h, &w, &v)); /* already small: a copy */
  CHECK(h == 3 && w == 3 && v[8] == 9);
  datamunge_free(v);
  CHECK_STATUS(datamunge_plot_pool_image(&im, 0, &h, &w, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pool_image: max_side must be positive");
  im.n_values = 8;
  CHECK_STATUS(datamunge_plot_pool_image(&im, 2, &h, &w, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "image_sheet: image values must be height \xc3\x97 width \xc3\x97 channels (1 or 3)");
  im.n_values = 9;

  {
    const double binary[4] = {0, 1, 1, 0};
    const double nan_value[1] = {NAN};
    datamunge_plot_SheetImage tiles[2] = {{2, 2, 1, binary, 4, {"c0", 2}}, {3, 3, 1, ramp, 9, {"", 0}}};
    datamunge_plot_SheetRow row = {{"layer", 5}, {"", 0}, tiles, 2, 0, 1, DATAMUNGE_PLOT_SHEET_SCALE_GREY};
    CHECK_STATUS(datamunge_plot_image_sheet(&row, 0, NULL, &d), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "image_sheet: no images");
    o.columns = 0;
    CHECK_STATUS(datamunge_plot_image_sheet(&row, 1, &o, &d), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "image_sheet: columns, max_side and tile must be positive");
    o.columns = 8;
    row.high = 0;
    CHECK_STATUS(datamunge_plot_image_sheet(&row, 1, &o, &d), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "image_sheet: each row needs finite low < high");
    row.high = 1;
    tiles[1].values = nan_value;
    tiles[1].height = tiles[1].width = 1;
    tiles[1].n_values = 1;
    CHECK_STATUS(datamunge_plot_image_sheet(&row, 1, &o, &d), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "image_sheet: values must be finite");
    tiles[1].values = ramp;
    tiles[1].height = tiles[1].width = 3;
    tiles[1].n_values = 9;

    CHECK_OK(datamunge_plot_image_sheet(&row, 1, NULL, &d));
    /* per tile: raster + frame (+ caption); row heading */
    CHECK(datamunge_plot_Diagram_item_count(d) == 2 + 1 + 2 + 1);
    CHECK_OK(datamunge_plot_Diagram_to_svg(d, &svg, &n));
    CHECK_CONTAINS(svg, ">c0</text>");
    CHECK_CONTAINS(svg, "fill=\"rgb(0,0,0)\"/>");
    CHECK_CONTAINS(svg, "fill=\"rgb(255,255,255)\"/>");
    datamunge_free(svg);
    datamunge_plot_Diagram_free(d);

    /* signed and heat scales use their palettes; a constant row merges into one run */
    row.scale = DATAMUNGE_PLOT_SHEET_SCALE_SIGNED;
    row.low = -1;
    tiles[0].values = flat;
    CHECK_OK(datamunge_plot_image_sheet(&row, 1, NULL, &d));
    CHECK_OK(datamunge_plot_Diagram_to_svg(d, &svg, &n));
    CHECK(count(svg, "<path d=\"M") >= 2);
    datamunge_free(svg);
    datamunge_plot_Diagram_free(d);
    row.scale = DATAMUNGE_PLOT_SHEET_SCALE_HEAT;
    CHECK_OK(datamunge_plot_image_sheet(&row, 1, NULL, &d));
    datamunge_plot_Diagram_free(d);
  }
  return check_finish();
}
