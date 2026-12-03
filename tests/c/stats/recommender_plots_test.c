/* C tests for stats/recommender_plots.h. */
#include <datamunge/stats/recommender_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  const double users[4] = {1, 0, 0, 1}, items[6] = {2, 0, 0, 1, -1, -1}, values[3] = {1, 2, 3};
  const datamunge_text names[3] = {{"a", 1}, {"b", 1}, {"c", 1}};
  const double s0[3] = {0.9, 0.1, 0.5}, s1[2] = {0.2, 0.2};
  const int r0[3] = {1, 0, 0}, r1[2] = {0, 1};
  datamunge_cvec_f64 s[2];
  datamunge_cvec_i32 r[2];
  datamunge_stats_PrecisionAtK pk = {0};
  datamunge_stats_PrecisionAtKView views[2];
  datamunge_stats_LatentFactorPlotOptions o = datamunge_stats_LatentFactorPlotOptions_default();
  datamunge_plot_RPlot* rp = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  const double prec_bad[1] = {0.5};

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  o.item_values = values, o.n_item_values = 3, o.item_labels = names, o.n_item_labels = 3;
  CHECK_OK(datamunge_stats_plot_latent_factors(&b, datamunge_cmat_f64_of(users, 2, 2), datamunge_cmat_f64_of(items, 3, 2), &o));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.title, "Latent factors"));
  /* item sum of squares 4 + 1 + 2 = 7, all shown */
  CHECK(text_is(v.subtitle, "2 users, 3 items, rank 2; these factors hold 100.0% of the item-factor sum of squares"));
  CHECK(text_is(v.x_label, "factor 1") && text_is(v.y_label, "factor 2"));
  CHECK(text_is(v.series[2].label, "users") && v.series[3].n_point_colors == 3);
  CHECK(text_is(v.series[v.n_series - 1].label, "c"));
  CHECK_NEAR(v.settings->y_min, -1 - 0.06 * 2, 1e-12);
  CHECK_STATUS(datamunge_stats_plot_latent_factors(&b, datamunge_cmat_f64_of(users, 2, 2), datamunge_cmat_f64_of(items, 2, 3), NULL),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_latent_factors: need users and items of the same rank");
  o.factor_y = 2;
  CHECK_STATUS(datamunge_stats_plot_latent_factors(&b, datamunge_cmat_f64_of(users, 2, 2), datamunge_cmat_f64_of(items, 3, 2), &o),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_latent_factors: factor out of range");
  o.factor_y = 1, o.n_item_labels = 2;
  CHECK_STATUS(datamunge_stats_plot_latent_factors(&b, datamunge_cmat_f64_of(users, 2, 2), datamunge_cmat_f64_of(items, 3, 2), &o),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_latent_factors: one value and label per item");
  datamunge_plot_RPlot_free(rp);

  s[0] = datamunge_cvec_f64_of(s0, 3), s[1] = datamunge_cvec_f64_of(s1, 2);
  r[0] = datamunge_cvec_i32_of(r0, 3), r[1] = datamunge_cvec_i32_of(r1, 2);
  CHECK_OK(datamunge_stats_precision_at_k(s, 2, r, 2, 3, &pk));
  /* user 0 ranks 0, 2, 1: precision 1, 1/2, 1/3; user 1 keeps order (tie): 0, 1/2 */
  CHECK(pk.max_k == 3 && pk.users[0] == 2 && pk.users[1] == 2 && pk.users[2] == 1);
  CHECK_NEAR(pk.precision[0], 0.5, 1e-15);
  CHECK_NEAR(pk.precision[1], 0.5, 1e-15);
  CHECK_NEAR(pk.precision[2], 1.0 / 3, 1e-15);
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  views[0].name = datamunge_text_of("model"), views[0].precision = pk.precision, views[0].size = 3;
  CHECK_OK(datamunge_stats_plot_precision_at_k(&b, views, 1, 0.25));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.subtitle, "at k = 3: model 0.333; chance 0.25"));
  CHECK(v.n_series == 3 && v.settings->y_max == 0.8);
  views[1].name = datamunge_text_of("x"), views[1].precision = prec_bad, views[1].size = 1;
  CHECK_STATUS(datamunge_stats_plot_precision_at_k(&b, views, 2, NAN), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_precision_at_k: curves differ in length");
  CHECK_STATUS(datamunge_stats_plot_precision_at_k(&b, views, 0, NAN), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_precision_at_k: no curves");
  datamunge_stats_PrecisionAtK_free(&pk);
  datamunge_plot_RPlot_free(rp);
  CHECK_STATUS(datamunge_stats_precision_at_k(s, 2, r, 1, 3, &pk), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "precision_at_k: one relevance list per user");
  CHECK_STATUS(datamunge_stats_precision_at_k(s, 2, r, 2, 0, &pk), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "precision_at_k: max_k must be positive");
  r[1] = datamunge_cvec_i32_of(r1, 1);
  CHECK_STATUS(datamunge_stats_precision_at_k(s, 2, r, 2, 3, &pk), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "precision_at_k: scores and relevance differ in length");
  CHECK(pk.precision == NULL);
  return check_finish();
}
