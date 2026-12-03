/* C tests for fda/functional_boxplot.h. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/fda/functional_boxplot.h>
#include <datamunge/plot/plot.h>

#include <math.h>
#include <string.h>

static void test_depth(void) {
  const double c[] = {0, 0, 1, 1, 2, 2};
  double d[3];
  CHECK_OK(datamunge_fda_modified_band_depth(datamunge_cmat_f64_of(c, 3, 2), d));
  /* Ranks 1, 2, 3 at both grid points: ((r-1)(n-r) + n - 1) / C(3, 2). */
  CHECK_NEAR(d[0], 2.0 / 3.0, 1e-15);
  CHECK_NEAR(d[1], 1.0, 1e-15);
  CHECK_NEAR(d[2], 2.0 / 3.0, 1e-15);
  /* Ties take average ranks: all equal curves have rank 2. */
  {
    const double e[] = {5, 5, 5};
    CHECK_OK(datamunge_fda_modified_band_depth(datamunge_cmat_f64_of(e, 3, 1), d));
    CHECK_NEAR(d[0], (1.0 + 2.0) / 3.0, 1e-15);
  }
  CHECK_STATUS(datamunge_fda_modified_band_depth(datamunge_cmat_f64_of(c, 1, 2), d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "modified_band_depth: need at least two curves and one grid point");
  CHECK_STATUS(datamunge_fda_modified_band_depth(datamunge_cmat_f64_of(c, 3, 0), d), DATAMUNGE_INVALID_ARGUMENT);
}

static void test_boxplot(void) {
  const double c[] = {0, 0, 1, 1, 2, 2, 3, 3, 30, 30};
  datamunge_fda_FunctionalBoxplot b;
  size_t i;
  CHECK_OK(datamunge_fda_functional_boxplot(datamunge_cmat_f64_of(c, 5, 2), 1.5, 0.5, &b));
  CHECK(b.curve_count == 5 && b.grid_size == 2);
  CHECK(b.median == 2);
  CHECK(b.n_central == 3);
  CHECK(b.central[0] == 1 && b.central[1] == 2 && b.central[2] == 3);
  CHECK(b.central_lower[0] == 1 && b.central_upper[0] == 3);
  CHECK(b.fence_lower[1] == -2 && b.fence_upper[1] == 6);
  CHECK(b.n_outliers == 1 && b.outliers[0] == 4);
  CHECK(b.whisker_lower[0] == 0 && b.whisker_upper[0] == 3);
  for (i = 0; i < 5; ++i) CHECK(b.depth[i] > 0 && b.depth[i] <= 1);
  datamunge_fda_FunctionalBoxplot_clear(&b);
  CHECK(b.depth == NULL && b.n_outliers == 0);
  datamunge_fda_FunctionalBoxplot_clear(NULL);
  CHECK_STATUS(datamunge_fda_functional_boxplot(datamunge_cmat_f64_of(c, 5, 2), -1, 0.5, &b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "functional_boxplot: factor must be nonnegative");
  CHECK_STATUS(datamunge_fda_functional_boxplot(datamunge_cmat_f64_of(c, 5, 2), 1.5, 0.0, &b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "functional_boxplot: central_fraction must be in (0, 1]");
  CHECK_STATUS(datamunge_fda_functional_boxplot(datamunge_cmat_f64_of(c, 1, 2), 1.5, 0.5, &b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(b.depth == NULL);
}

static void test_plot(void) {
  const double c[] = {0, 0, 1, 1, 2, 2, 3, 3, 30, 30};
  const double grid[] = {0, 1};
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder pb;
  datamunge_plot_PlotView v;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  pb = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_fda_plot_functional_boxplot(&pb, grid, 2, datamunge_cmat_f64_of(c, 5, 2), 1.5));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(v.subtitle.size == strlen("5 curves; median curve 3; 1 outlier(s): 5"));
  CHECK(v.subtitle.size && memcmp(v.subtitle.data, "5 curves; median curve 3; 1 outlier(s): 5", v.subtitle.size) == 0);
  /* 4 faint curves, band, 2 central edges, 2 whiskers, median, outlier line and its label. */
  CHECK(v.n_series == 12);
  CHECK(v.series[11].kind == DATAMUNGE_PLOT_KIND_TEXT);
  CHECK(v.settings->has_y_limits);
  CHECK_STATUS(datamunge_fda_plot_functional_boxplot(&pb, grid, 1, datamunge_cmat_f64_of(c, 5, 2), 1.5),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_functional_boxplot: one grid point per column");
  datamunge_plot_RPlot_free(plot);
}

int main(void) {
  test_depth();
  test_boxplot();
  test_plot();
  return check_finish();
}
