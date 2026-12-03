/* C tests for stats/class_conditional_plots.h. */
#include <datamunge/stats/class_conditional_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  datamunge_text classes[2];
  datamunge_plot_RPlot* rp = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  classes[0] = datamunge_text_of("a"), classes[1] = datamunge_text_of("b");

  {
    const double mean[2] = {0, 2}, sd[2] = {1, 1}, ra[2] = {0.5, -0.5};
    datamunge_cvec_f64 rug[2];
    rug[0] = datamunge_cvec_f64_of(ra, 2), rug[1] = datamunge_cvec_f64_of(NULL, 0);
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_stats_plot_class_density_panel(&b, classes, 2, mean, sd, rug, true, datamunge_text_of("len")));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(text_is(v.title, "len") && text_is(v.x_label, "len") && text_is(v.y_label, "density"));
    CHECK(text_is(v.subtitle, "largest mean gap 2 pooled SDs"));
    /* two densities and the rug of class a */
    CHECK(v.n_series == 3 && v.series[0].nx == 241 && text_is(v.series[1].label, "b"));
    CHECK_NEAR(v.series[0].y[120], exp(-0.5) / sqrt(2 * 3.141592653589793), 1e-15);
    CHECK(v.series[2].kind == DATAMUNGE_PLOT_KIND_SEGMENT);
    /* peak 0.399: ticks every 0.05 from 0 to 0.35 */
    CHECK(v.n_y_tick_positions == 8 && text_is(v.y_tick_labels[7], "0.35"));
    datamunge_plot_RPlot_free(rp);
  }
  {
    const double mean[2] = {NAN, NAN}, sd[2] = {1, 1};
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    b = datamunge_plot_RPlot_builder(rp);
    CHECK_STATUS(datamunge_stats_plot_class_density_panel(&b, classes, 2, mean, sd, NULL, false, datamunge_text_of("x")),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_class_conditionals: density scale is degenerate");
    datamunge_plot_RPlot_free(rp);
  }
  {
    datamunge_text levels[2];
    const size_t bc[3] = {0, 1, 0}, bl[3] = {0, 0, 1};
    const double pr[3] = {0.25, 0.5, 0.75};
    levels[0] = datamunge_text_of("L0"), levels[1] = datamunge_text_of("L1");
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_stats_plot_class_level_panel(&b, classes, 2, levels, 2, bc, bl, pr, 3, true, datamunge_text_of("c")));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(v.n_series == 3 && v.series[1].x[0] == -0.4 + 0.4 && v.series[2].y[2] == 0.75);
    CHECK(v.n_legend == 2 && text_is(v.legend_labels[1], "b"));
    CHECK(v.n_x_tick_labels == 2 && v.settings->x_max == 1.6);
    CHECK(text_is(v.y_label, "P(level | class)"));
    datamunge_plot_RPlot_free(rp);
  }
  {
    datamunge_text names[2];
    const double d[2] = {1.5, -0.5};
    names[0] = datamunge_text_of("x1"), names[1] = datamunge_text_of("x2");
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_stats_plot_evidence(&b, names, d, 2, datamunge_text_of("yes"), datamunge_text_of("no")));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(text_is(v.title, "Evidence for yes against no"));
    CHECK(text_is(v.subtitle, "log odds yes : no = 1 (posterior ratio 2.718)"));
    CHECK(v.n_y_tick_labels == 3 && text_is(v.y_tick_labels[2], "log posterior odds"));
    CHECK(text_is(v.series[2].label, "  +1.50"));
    CHECK(v.n_legend == 2 && text_is(v.legend_labels[0], "favours yes"));
    CHECK(v.n_ablines == 1 && v.ablines[0].vertical);
    CHECK_STATUS(datamunge_stats_plot_evidence(&b, names, d, 0, datamunge_text_of("yes"), datamunge_text_of("no")),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_evidence: no additive terms");
    datamunge_plot_RPlot_free(rp);
  }
  return check_finish();
}
