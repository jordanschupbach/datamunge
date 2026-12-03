/* C tests for fda/coefficient_function_plots.h. */
#include <datamunge/fda/coefficient_function_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

typedef struct {
  double values[2];
  int calls;
  int fail_every;
  int grow_at;
} Ctx;

/* Returns the mean row index and its negative; optionally fails or changes length. */
static datamunge_status refit(void* user, const size_t* rows, size_t n, const double** values, size_t* m, bool* failed) {
  Ctx* c = (Ctx*)user;
  double s = 0;
  size_t i;
  ++c->calls;
  if (c->fail_every && c->calls % c->fail_every == 0) {
    *failed = true;
    return DATAMUNGE_OK;
  }
  for (i = 0; i < n; ++i) s += (double)rows[i];
  c->values[0] = s / (double)n, c->values[1] = -s / (double)n;
  *values = c->values;
  *m = c->calls == c->grow_at ? 1 : 2;
  return DATAMUNGE_OK;
}

int main(void) {
  Ctx ctx = {{0, 0}, 0, 0, 0};
  datamunge_fda_FunctionBand band = {0};
  const double t[4] = {0, 1, 2, 3}, est[4] = {1, 2, -1, 0}, lo[4] = {0.5, 1, -2, -1}, hi[4] = {1.5, 3, -0.5, 1};
  datamunge_plot_RPlot* rp = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;

  CHECK_OK(datamunge_fda_bootstrap_function_band(5, refit, &ctx, 40, 0.9, 7, &band));
  CHECK(ctx.calls == 40 && band.n == 2 && band.replicates == 40 && band.failures == 0 && band.level == 0.9);
  /* Means of indices in [0, 4]; the second point mirrors the first. */
  CHECK(band.lower[0] >= 0 && band.upper[0] <= 4 && band.lower[0] <= band.upper[0]);
  CHECK_NEAR(band.lower[1], -band.upper[0], 1e-12);
  CHECK_NEAR(band.upper[1], -band.lower[0], 1e-12);
  datamunge_fda_FunctionBand_free(&band);
  CHECK(band.lower == NULL && band.n == 0);

  ctx.calls = 0, ctx.fail_every = 2;
  CHECK_OK(datamunge_fda_bootstrap_function_band(5, refit, &ctx, 30, 0.5, 1, &band));
  CHECK(band.replicates == 15 && band.failures == 15);
  datamunge_fda_FunctionBand_free(&band);
  ctx.calls = 0, ctx.fail_every = 0, ctx.grow_at = 3;
  CHECK_STATUS(datamunge_fda_bootstrap_function_band(5, refit, &ctx, 30, 0.5, 1, &band), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bootstrap_function_band: refits differ in length");
  ctx.calls = 0, ctx.grow_at = 0, ctx.fail_every = 1;
  CHECK_STATUS(datamunge_fda_bootstrap_function_band(5, refit, &ctx, 30, 0.5, 1, &band), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bootstrap_function_band: fewer than 10 refits succeeded");
  CHECK_STATUS(datamunge_fda_bootstrap_function_band(1, refit, &ctx, 30, 0.5, 1, &band), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bootstrap_function_band: need at least two subjects");
  CHECK_STATUS(datamunge_fda_bootstrap_function_band(5, refit, &ctx, 9, 0.5, 1, &band), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bootstrap_function_band: need at least 10 replicates");
  CHECK_STATUS(datamunge_fda_bootstrap_function_band(5, refit, &ctx, 10, 1.0, 1, &band), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bootstrap_function_band: level must be in (0, 1)");

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_fda_plot_coefficient_function(&b, t, 4, est, 4, lo, 4, hi, 4, 0.95, NULL, 0,
                                                   datamunge_text_of("Coefficient function")));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.title, "Coefficient function"));
  /* Excludes zero on [0, 1] (above) and at t = 2 (below): 1 / 3 of the domain. */
  CHECK(text_is(v.subtitle, "band excludes zero on 33.33% of the domain: [0, 1], [2, 2]"));
  CHECK(v.n_series == 5);
  CHECK(v.series[0].kind == DATAMUNGE_PLOT_KIND_POLYGON && v.series[0].nx == 8);
  CHECK(text_is(v.series[1].label, "95% pointwise band"));
  CHECK(text_is(v.series[4].label, "estimate"));
  CHECK(text_is(v.y_label, "\xCE\xB2(t)"));
  CHECK_NEAR(v.settings->y_max, 3 + 0.4 * (5 + 1e-12), 1e-12);
  datamunge_plot_RPlot_free(rp);

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_fda_plot_coefficient_function(&b, t, 4, est, 4, NULL, 0, NULL, 0, 0.95, est, 4,
                                                   datamunge_text_of("T")));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.subtitle, "no band") && v.n_series == 3);
  CHECK_STATUS(datamunge_fda_plot_coefficient_function(&b, t, 1, est, 1, NULL, 0, NULL, 0, 0.95, NULL, 0,
                                                       datamunge_text_of("T")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_coefficient_function: need at least two points and one estimate per point");
  CHECK_STATUS(datamunge_fda_plot_coefficient_function(&b, t, 4, est, 4, lo, 3, hi, 4, 0.95, NULL, 0,
                                                       datamunge_text_of("T")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_coefficient_function: band length differs");
  CHECK_STATUS(datamunge_fda_plot_coefficient_function(&b, t, 4, est, 4, NULL, 0, NULL, 0, 0.95, est, 3,
                                                       datamunge_text_of("T")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_coefficient_function: truth length differs");
  datamunge_plot_RPlot_free(rp);
  return check_finish();
}
