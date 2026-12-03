/** @file table_figure_test.c
 *  @brief Plot-font text widths (kerning, UTF-8, missing glyphs) and table figures. */
#include <datamunge/plot/table_figure.h>

#include "../check.h"

#include <math.h>
#include <string.h>

static datamunge_text T(const char* s) {
  datamunge_text t;
  t.data = s;
  t.size = strlen(s);
  return t;
}

int main(void) {
  CHECK(datamunge_plot_measure_text(T(""), 12) == 0.0);
  const double a = datamunge_plot_measure_text(T("a"), 10);
  CHECK(a > 0);
  CHECK(datamunge_plot_measure_text(T("aa"), 10) == 2 * a);
  CHECK(datamunge_plot_measure_text(T("a"), 20) == 2 * a);
  /* kerning: "AV" is narrower than "A" + "V" */
  CHECK(datamunge_plot_measure_text(T("AV"), 10) <
        datamunge_plot_measure_text(T("A"), 10) + datamunge_plot_measure_text(T("V"), 10));
  /* a glyph the font lacks, and malformed UTF-8 (U+FFFD), measure as '?' */
  const double q = datamunge_plot_measure_text(T("?"), 10);
  CHECK(datamunge_plot_measure_text(T("\xe4\xb8\xad"), 10) == q);
  CHECK(datamunge_plot_measure_text(T("\xff"), 10) == q);
  CHECK(datamunge_plot_measure_text(T("\xc3"), 10) == q);
  CHECK(datamunge_plot_measure_text(T("\xc3\xbc"), 10) > 0 && datamunge_plot_measure_text(T("\xc3\xbc"), 10) != q);

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(plot);
  datamunge_plot_TableFigureOptions o = datamunge_plot_TableFigureOptions_default();
  datamunge_text header[2] = {T("Rule"), T("n")};
  datamunge_text cells[4] = {T("x \xe2\x89\xa4 1"), T("4"), T("x > 1"), T("6")};
  size_t sizes[2] = {2, 2};
  CHECK_STATUS(datamunge_plot_table_figure(&b, header, 0, cells, sizes, 2, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "table_figure: need at least one column");
  o.font_size = 0;
  CHECK_STATUS(datamunge_plot_table_figure(&b, header, 2, cells, sizes, 2, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "table_figure: font size must be positive");
  o.font_size = 13;
  sizes[1] = 1;
  CHECK_STATUS(datamunge_plot_table_figure(&b, header, 2, cells, sizes, 2, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "table_figure: every row needs one cell per column");
  sizes[1] = 2;
  const char right[2] = {0, 1};
  o.right_align = right;
  o.n_right_align = 2;
  o.title = T("Rules");
  CHECK_OK(datamunge_plot_table_figure(&b, header, 2, cells, sizes, 2, &o));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(plot, &v);
  /* header box, row 2 band, 3 rules, 6 cell texts */
  CHECK(v.n_series == 1 + 1 + 3 + 6);
  CHECK(v.series[5].kind == DATAMUNGE_PLOT_KIND_TEXT && v.series[5].text_hjust == 0.0);
  CHECK(v.series[6].text_hjust == 1.0);
  CHECK(v.settings->hide_axes && !v.settings->show_grid && v.settings->has_margins);
  CHECK(v.settings->margin_top == 56.0);
  CHECK(v.title.size == 5 && memcmp(v.title.data, "Rules", 5) == 0);
  const double row_h = 1.9 * 13;
  CHECK_NEAR(v.settings->y_max, 3 * row_h, 1e-12);
  CHECK(v.settings->height == (size_t)ceil(3 * row_h + 56 + 16));
  datamunge_plot_RPlot_free(plot);
  return check_finish();
}
