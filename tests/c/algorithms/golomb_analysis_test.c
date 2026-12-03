/* C tests for algorithms/golomb_analysis.h. */
#include <datamunge/algorithms/golomb_analysis.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  double e = 0;
  /* M = 1 is unary: expected length 1 + a / (1 - a). */
  CHECK_OK(datamunge_algorithms_golomb_geometric_expected(.5, 1, &e));
  CHECK_NEAR(e, 2, 1e-15);
  CHECK_OK(datamunge_algorithms_golomb_geometric_expected(0, 4, &e));
  CHECK(e == 3); /* codeword of 0 with M = 4: "0" + two remainder bits */
  /* M = 2: width 1, cutoff 0 -> 1 + 1 / (1 - a^2). */
  CHECK_OK(datamunge_algorithms_golomb_geometric_expected(.5, 2, &e));
  CHECK_NEAR(e, 1 + 1 / .75, 1e-15);
  CHECK_STATUS(datamunge_algorithms_golomb_geometric_expected(1, 2, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "geometric tail ratio must be in [0,1)");
  CHECK_STATUS(datamunge_algorithms_golomb_geometric_expected(.5, 0, &e), DATAMUNGE_INVALID_ARGUMENT);

  const int ps[2] = {1, 4};
  double t[8];
  CHECK_OK(datamunge_algorithms_golomb_geometric_table(.5, ps, 2, 200, t));
  CHECK(t[0] == 1 && t[1] == 4);
  CHECK_NEAR(t[2], 2, 1e-15);
  CHECK_NEAR(t[4], t[2], 1e-12); /* window 200 is effectively complete */
  CHECK(t[6] == pow(.5, 200));
  CHECK_STATUS(datamunge_algorithms_golomb_geometric_table(.5, ps, 2, 0, t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "geometric window must be positive");
  CHECK_STATUS(datamunge_algorithms_golomb_geometric_table(2, ps, 2, 0, t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "geometric tail ratio must be in [0,1)");

  const uint64_t vs[3] = {0, 5, 9};
  double* tab = NULL;
  size_t rows = 0;
  CHECK_OK(datamunge_algorithms_golomb_length_table(vs, 3, ps, 2, &tab, &rows));
  CHECK(rows == 6);
  /* Row 3 is (5, M = 4): quotient 1 -> unary 2, remainder 2 bits, 4 total. */
  CHECK(tab[3] == 5 && tab[6 + 3] == 4 && tab[12 + 3] == 4 && tab[18 + 3] == 2 && tab[24 + 3] == 2);
  CHECK(tab[12 + 2] == 6); /* 5 in unary: six bits */
  datamunge_free(tab);
  const int bad[2] = {1, 0};
  CHECK_STATUS(datamunge_algorithms_golomb_length_table(NULL, 0, bad, 2, &tab, &rows), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_algorithms_golomb_length_table(vs, 3, NULL, 0, &tab, &rows));
  CHECK(tab == NULL && rows == 0);

  datamunge_plot_RPlot* rp = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_algorithms_golomb_length_plot(&b, vs, 3, ps, 2));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(v.n_series == 2);
  CHECK(text_is(v.series[0].label, "M=1") && text_is(v.series[1].label, "M=4"));
  CHECK(v.series[0].y[2] == 10 && v.series[1].color.r == 220);
  CHECK(v.settings->has_y_limits && v.settings->y_max == 10 * 1.3 + 1);
  CHECK(text_is(v.title, "Golomb codeword length: unary versus remainder"));
  CHECK_STATUS(datamunge_algorithms_golomb_length_plot(&b, vs, 0, ps, 2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Golomb plot needs values and parameters");
  CHECK_STATUS(datamunge_algorithms_golomb_length_plot(&b, vs, 3, bad, 2), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(rp);
  return check_finish();
}
