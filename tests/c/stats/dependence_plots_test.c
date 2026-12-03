/* Tests for dependence_plots.h: correlation heatmap, partial-correlation network and
 * distance-correlation matrix. */
#include <datamunge/stats/dependence_plots.h>

#include <datamunge/plot/plot.h>

#include "../check.h"

#include <math.h>
#include <string.h>

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

static int text_has(datamunge_text t, const char* s) {
  const size_t n = strlen(s);
  size_t i;
  for (i = 0; i + n <= t.size; ++i)
    if (memcmp(t.data + i, s, n) == 0) return 1;
  return 0;
}

#define N 40
static double a[N], b[N], c[N];

static void fill(void) {
  int i;
  for (i = 0; i < N; ++i) {
    a[i] = sin(0.7 * i) + 0.1 * i;
    b[i] = 2 * a[i] + 0.3 * cos(1.3 * i);
    c[i] = cos(2.1 * i);
  }
}

static datamunge_plot_RPlot* fresh(datamunge_plot_PlotBuilder* b) {
  datamunge_plot_RPlot* p = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&p));
  *b = datamunge_plot_RPlot_builder(p);
  return p;
}

static void test_correlation(void) {
  const datamunge_cvec_f64 cols[3] = {{a, N, 1}, {b, N, 1}, {c, N, 1}};
  const datamunge_text names[3] = {{"a", 1}, {"b", 1}, {"c", 1}};
  datamunge_plot_PlotBuilder pb;
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot* p = fresh(&pb);
  CHECK_OK(datamunge_stats_plot_correlation_matrix(&pb, cols, 3, names, 3, 0.9));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.title, "Correlation matrix"));
  CHECK(text_has(v.subtitle, "Pearson r with 90% Fisher-z intervals;"));
  CHECK(text_has(v.subtitle, "of 3 exclude 0 (unadjusted); n = 40"));
  /* Three pairs (cell, r, interval) and three diagonal cells with names. */
  CHECK(v.n_series == 3 * 3 + 3 * 2);
  CHECK(text_is(v.series[12].label, "b"));
  CHECK(v.settings->hide_axes && v.settings->x_max == 3.0);
  datamunge_plot_RPlot_free(p);
  p = fresh(&pb);
  CHECK_STATUS(datamunge_stats_plot_correlation_matrix(&pb, cols, 1, NULL, 0, 0.9), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_correlation_matrix: need at least 2 variables");
  CHECK_STATUS(datamunge_stats_plot_correlation_matrix(&pb, cols, 3, names, 2, 0.9), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_correlation_matrix: one name per variable");
  CHECK_STATUS(datamunge_stats_plot_correlation_matrix(&pb, cols, 3, NULL, 0, 1.5), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_correlation_matrix: confidence must lie in (0, 1)");
  {
    const datamunge_cvec_f64 short_cols[2] = {{a, 3, 1}, {b, 3, 1}};
    const double k[4] = {1, 1, 1, 1};
    const datamunge_cvec_f64 constant[2] = {{a, 4, 1}, {k, 4, 1}};
    const datamunge_cvec_f64 ragged[2] = {{a, 5, 1}, {b, 6, 1}};
    CHECK_STATUS(datamunge_stats_plot_correlation_matrix(&pb, short_cols, 2, NULL, 0, 0.9), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_correlation_matrix: need at least 4 observations");
    CHECK_STATUS(datamunge_stats_plot_correlation_matrix(&pb, constant, 2, NULL, 0, 0.9), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_correlation_matrix: constant variable");
    CHECK_STATUS(datamunge_stats_plot_correlation_matrix(&pb, ragged, 2, NULL, 0, 0.9), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_correlation_matrix: variables must have equal lengths");
  }
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 0);
  datamunge_plot_RPlot_free(p);
}

static void test_network(void) {
  const datamunge_cvec_f64 cols[3] = {{a, N, 1}, {b, N, 1}, {c, N, 1}};
  datamunge_plot_PlotBuilder pb;
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot* p = fresh(&pb);
  CHECK_OK(datamunge_stats_plot_partial_correlation_network(&pb, cols, 3, NULL, 0, 0.05));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.title, "Partial-correlation network"));
  CHECK(text_has(v.subtitle, "edges: Holm-adjusted p < 0.05 for r given all others;"));
  CHECK(text_has(v.subtitle, "of 3 pairs"));
  /* a and b are strongly linked: the first layer is their edge, drawn blue and thick. */
  CHECK(v.series[0].kind == DATAMUNGE_PLOT_KIND_SEGMENT && v.series[0].color.b == 235);
  CHECK(v.series[0].stroke_width > 10);
  /* The last layers are the three nodes, each a marker and a name. */
  CHECK(text_is(v.series[v.n_series - 1].label, "X3"));
  CHECK(v.series[v.n_series - 2].kind == DATAMUNGE_PLOT_KIND_SCATTER);
  datamunge_plot_RPlot_free(p);
  p = fresh(&pb);
  CHECK_STATUS(datamunge_stats_plot_partial_correlation_network(&pb, cols, 3, NULL, 0, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_partial_correlation_network: alpha must lie in (0, 1)");
  {
    const datamunge_cvec_f64 few[3] = {{a, 4, 1}, {b, 4, 1}, {c, 4, 1}};
    const datamunge_cvec_f64 more[5] = {{a, 4, 1}, {b, 4, 1}, {c, 4, 1}, {a + 1, 4, 1}, {b + 1, 4, 1}};
    CHECK_OK(datamunge_stats_plot_partial_correlation_network(&pb, few, 3, NULL, 0, 0.5));
    CHECK_STATUS(datamunge_stats_plot_partial_correlation_network(&pb, more, 5, NULL, 0, 0.5),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_partial_correlation_network: need more observations than variables");
  }
  datamunge_plot_RPlot_free(p);
}

static void test_distance(void) {
  /* Strided columns: a and c interleaved. */
  double inter[2 * N];
  datamunge_cvec_f64 cols[2];
  datamunge_plot_PlotBuilder pb;
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot* p;
  int i;
  for (i = 0; i < N; ++i) inter[2 * i] = a[i], inter[2 * i + 1] = b[i];
  cols[0].data = inter, cols[0].size = N, cols[0].stride = 2;
  cols[1].data = inter + 1, cols[1].size = N, cols[1].stride = 2;
  p = fresh(&pb);
  CHECK_OK(datamunge_stats_plot_distance_correlation_matrix(&pb, cols, 2, NULL, 0, 0.05));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.title, "Distance correlation"));
  CHECK(text_is(v.subtitle, "lower: distance correlation (* Holm p < 0.05); upper: |Pearson r|"));
  CHECK(v.n_series == 4 + 4);
  CHECK(v.series[1].kind == DATAMUNGE_PLOT_KIND_TEXT && v.series[1].label.size == 5 &&
        v.series[1].label.data[4] == '*');
  CHECK(text_is(v.series[7].label, "X2"));
  datamunge_plot_RPlot_free(p);
  p = fresh(&pb);
  CHECK_STATUS(datamunge_stats_plot_distance_correlation_matrix(&pb, cols, 2, NULL, 0, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_distance_correlation_matrix: alpha must lie in (0, 1)");
  datamunge_plot_RPlot_free(p);
}

int main(void) {
  fill();
  test_correlation();
  test_network();
  test_distance();
  return check_finish();
}
