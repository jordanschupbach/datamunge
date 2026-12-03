/** @file ziggurat_test.c
 *  @brief C tests for algorithms/ziggurat.h. */
#include "../check.h"

#include <datamunge/algorithms/ziggurat.h>
#include <datamunge/base/alloc.h>
#include <datamunge/base/status.h>
#include <math.h>

int main(void) {
  double x[257], ratio[256];
  CHECK_STATUS(datamunge_algorithms_ziggurat_tables(100, x, ratio), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ZigguratNormal: layers must be 128 or 256");
  CHECK_OK(datamunge_algorithms_ziggurat_tables(256, x, ratio));
  CHECK(x[1] == 3.6541528853610088 && x[256] == 0 && ratio[255] == 0);
  for (int i = 1; i < 256; ++i) CHECK(x[i + 1] < x[i]);
  datamunge_algorithms_ZigguratTables t = {256, x, ratio};

  /* Equal-area strips: every rectangle (and the base strip) has area close to V. */
  double lower[256], upper[256], area[256];
  datamunge_algorithms_ziggurat_table(&t, lower, upper, area);
  CHECK_NEAR(area[5], 0.00492867323399, 1e-9);
  CHECK(lower[0] == 0 && upper[255] == 1);

  /* Mean and variance of many draws. */
  double* v = NULL;
  CHECK_OK(datamunge_algorithms_ziggurat_draw(&t, 200000, 7, 2, 3, &v));
  double s = 0, s2 = 0;
  for (int i = 0; i < 200000; ++i) s += v[i];
  s /= 200000;
  for (int i = 0; i < 200000; ++i) s2 += (v[i] - s) * (v[i] - s);
  s2 /= 199999;
  CHECK_NEAR(s, 2, 0.05);
  CHECK_NEAR(sqrt(s2), 3, 0.05);
  datamunge_free(v);
  CHECK_STATUS(datamunge_algorithms_ziggurat_draw(&t, 3, 7, 0, -1, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ZigguratNormal::draw: invalid mean or sd");

  datamunge_algorithms_ZigguratDiagnostics d;
  CHECK_OK(datamunge_algorithms_ziggurat_diagnostics(&t, 100000, 1, &d));
  CHECK(d.fast + d.wedge + d.tail == d.draws && d.proposals == d.draws + d.rejected);
  CHECK_NEAR(d.fast_per_proposal, d.expected_fast_per_proposal, 0.01);
  CHECK_STATUS(datamunge_algorithms_ziggurat_diagnostics(&t, 0, 1, &d), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_random_MersenneTwister64 e;
  datamunge_random_MersenneTwister64_seed(&e, 3);
  datamunge_random_Source src = datamunge_random_MersenneTwister64_source(&e);
  datamunge_algorithms_ZigguratMeasurement m;
  CHECK_OK(datamunge_algorithms_ziggurat_measure(&t, &src, 1, 0, 10, &m));
  CHECK(m.mc_mean == 1 && m.mc_sd == 0 && m.mc_positive == 1 && m.normal_positive == 1 && m.mc_positive_se == 0);
  CHECK_OK(datamunge_algorithms_ziggurat_measure(&t, &src, 0, 1, 50000, &m));
  CHECK_NEAR(m.mc_positive, 0.5, 0.02);
  CHECK(m.normal_positive == 0.5);
  CHECK_STATUS(datamunge_algorithms_ziggurat_measure(&t, &src, 0, 1, 1, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "simulate_measurements: need at least two draws");
  CHECK_STATUS(datamunge_algorithms_ziggurat_measure(&t, &src, NAN, 1, 2, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "simulate_measurements: invalid mean or standard error");

  {
    datamunge_plot_RPlot* rp = NULL;
    datamunge_plot_PlotView pv;
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_algorithms_ziggurat_plot_envelope(&b, &t, 16));
    datamunge_plot_RPlot_view(rp, &pv);
    CHECK(pv.n_series == 1 + 16 + 1 && pv.settings->width == 900 && pv.settings->height == 480);
    CHECK(pv.series[17].nx == 501);
    CHECK_STATUS(datamunge_algorithms_ziggurat_plot_envelope(&b, &t, 0), DATAMUNGE_INVALID_ARGUMENT);
    datamunge_plot_RPlot_free(rp);
  }
  return check_finish();
}
