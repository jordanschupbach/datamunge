/* C tests for algorithms/kabsch_analysis.h. */
#include <datamunge/algorithms/kabsch_analysis.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  double src[18], tgt[18], exact[18];
  datamunge_algorithms_kabsch_demo_source(src);
  CHECK(src[3] == 2 && src[16] == 1 && src[17] == 2);
  CHECK_OK(datamunge_algorithms_kabsch_demo_target(0, exact));
  /* A rotation about (1,1,1) keeps the origin, so point 0 is the shift (5, -2, 1). */
  CHECK(exact[0] == 5 && exact[1] == -2 && exact[2] == 1);
  /* Rigid motion preserves distances. */
  for (int i = 1; i < 6; ++i) {
    const double d0 = src[3 * i] * src[3 * i] + src[3 * i + 1] * src[3 * i + 1] + src[3 * i + 2] * src[3 * i + 2];
    const double dx = exact[3 * i] - 5, dy = exact[3 * i + 1] + 2, dz = exact[3 * i + 2] - 1;
    CHECK_NEAR(dx * dx + dy * dy + dz * dz, d0, 1e-12);
  }
  CHECK_OK(datamunge_algorithms_kabsch_demo_target(.5, tgt));
  CHECK(tgt[0] == exact[0] - .5 && tgt[1] == exact[1] + .5 && tgt[2] == exact[2] - .5);
  CHECK(tgt[3] == exact[3] + .5 && tgt[4] == exact[4] - .5 && tgt[5] == exact[5] + .5);
  CHECK_STATUS(datamunge_algorithms_kabsch_demo_target(-1, tgt), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Kabsch fixture amplitude");
  CHECK_STATUS(datamunge_algorithms_kabsch_demo_target(NAN, tgt), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_algorithms_kabsch_demo_target(1.7e308, tgt)); /* huge but finite: no overflow */
  CHECK(isfinite(tgt[0]));
  CHECK_OK(datamunge_algorithms_kabsch_demo_target(.5, tgt));

  datamunge_plot_RPlot* rp = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_algorithms_kabsch_xy_plot(&b, src, 6, tgt, 6, exact, 6, 10000));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(v.n_series == 3);
  CHECK(text_is(v.series[0].label, "source") && v.series[0].nx == 6 && v.series[0].y[3] == 2);
  CHECK(text_is(v.series[1].label, "target") && v.series[1].marker_size == 6);
  CHECK(text_is(v.series[2].label, "aligned") && v.series[2].marker_size == 3);
  CHECK(v.settings->width == 850 && v.settings->x_max - v.settings->x_min == v.settings->y_max - v.settings->y_min);
  CHECK(text_is(v.title, "Actual rigid alignment: xy projection"));
  datamunge_plot_RPlot_free(rp);

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_STATUS(datamunge_algorithms_kabsch_xy_plot(&b, src, 6, tgt, 6, exact, 6, 5), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Kabsch complete display ceiling");
  CHECK_STATUS(datamunge_algorithms_kabsch_xy_plot(&b, src, 6, tgt, 5, exact, 6, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Kabsch display shape");
  CHECK_STATUS(datamunge_algorithms_kabsch_xy_plot(&b, src, 0, tgt, 0, exact, 0, 0), DATAMUNGE_INVALID_ARGUMENT);
  exact[17] = NAN;
  CHECK_STATUS(datamunge_algorithms_kabsch_xy_plot(&b, src, 6, tgt, 6, exact, 6, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Kabsch nonfinite display");
  datamunge_plot_RPlot_free(rp);
  return check_finish();
}
