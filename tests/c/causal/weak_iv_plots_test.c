/* C tests for causal/weak_iv_plots.h. */
#include <datamunge/causal/weak_iv_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  enum { N = 40 };
  double z[N], d[N], y[N], dup[2 * N];
  const double grid[3] = {2, -1, 0.5}, one[1] = {0};
  datamunge_causal_WeakIvOptions o = datamunge_causal_WeakIvOptions_default();
  datamunge_plot_RPlot *rf = NULL, *ra = NULL;
  datamunge_plot_PlotBuilder fb, ab;
  datamunge_plot_PlotView vf, va;
  int i;
  for (i = 0; i < N; ++i) {
    z[i] = (i % 2 ? 1.0 : -1.0) * (1 + i % 5);
    d[i] = 0.8 * z[i] + 0.1 * ((i * 7) % 11 - 5);
    y[i] = 2 * d[i] + 0.2 * ((i * 3) % 7 - 3);
    dup[2 * i] = z[i], dup[2 * i + 1] = 2 * z[i];
  }
  CHECK_OK(datamunge_plot_RPlot_create(&rf));
  CHECK_OK(datamunge_plot_RPlot_create(&ra));
  fb = datamunge_plot_RPlot_builder(rf);
  ab = datamunge_plot_RPlot_builder(ra);
  CHECK_OK(datamunge_causal_plot_weak_iv(&fb, &ab, y, N, d, N, z, N, 1, NULL, 0, 0, &o, NULL, 0));
  datamunge_plot_RPlot_view(rf, &vf);
  datamunge_plot_RPlot_view(ra, &va);
  CHECK(text_is(vf.title, "First stage"));
  CHECK(strncmp(vf.subtitle.data, "F = ", 4) == 0 && strstr(vf.subtitle.data, " on 1 and 38 df") != NULL);
  /* scatter of N points and the diagonal over the range of the partialled regressor */
  CHECK(vf.n_series == 2 && vf.series[0].nx == N && vf.series[1].x[0] == vf.series[1].y[0]);
  CHECK(vf.settings->x_min == vf.series[1].x[0] && vf.settings->y_max == vf.series[1].x[1]);
  CHECK(text_is(va.title, "Anderson–Rubin confidence set"));
  CHECK(strncmp(va.subtitle.data, "95% AR set is bounded; 2SLS 2", 29) == 0);
  CHECK(text_is(va.series[0].label, "Anderson–Rubin p-value") && va.series[0].nx == 201);
  /* the p-value peaks near the estimate and the AR bar lies inside the grid */
  CHECK(va.n_ablines == 1 && va.ablines[0].value == 0.05);
  CHECK(va.series[1].kind == DATAMUNGE_PLOT_KIND_SEGMENT && va.series[1].y[0] == 1.1);
  CHECK(text_is(va.x_label, "Hypothesised coefficient β₀") && va.settings->y_max == 1.44);
  datamunge_plot_RPlot_free(ra);

  CHECK_OK(datamunge_plot_RPlot_create(&ra));
  ab = datamunge_plot_RPlot_builder(ra);
  CHECK_OK(datamunge_causal_plot_weak_iv(&fb, &ab, y, N, d, N, z, N, 1, NULL, 0, 0, NULL, grid, 3));
  datamunge_plot_RPlot_view(ra, &va);
  CHECK(va.series[0].nx == 3 && va.series[0].x[0] == -1 && va.series[0].x[2] == 2);
  CHECK(va.settings->x_min == -1 && va.settings->x_max == 2);
  CHECK_STATUS(datamunge_causal_plot_weak_iv(&fb, &ab, y, N, d, N, z, N, 1, NULL, 0, 0, &o, one, 1),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_weak_iv: need at least two grid points");
  CHECK_STATUS(datamunge_causal_plot_weak_iv(&fb, &ab, y, N, d, N - 1, z, N, 1, NULL, 0, 0, &o, NULL, 0),
               DATAMUNGE_INVALID_ARGUMENT);
  /* collinear instruments: rejected by the inference already */
  CHECK(datamunge_causal_plot_weak_iv(&fb, &ab, y, N, d, N, dup, N, 2, NULL, 0, 0, &o, NULL, 0) != DATAMUNGE_OK);
  datamunge_plot_RPlot_free(rf);
  datamunge_plot_RPlot_free(ra);
  return check_finish();
}
