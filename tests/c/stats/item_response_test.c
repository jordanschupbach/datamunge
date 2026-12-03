/* C tests for stats/item_response.h. */
#include <datamunge/stats/item_response.h>

#include "../check.h"

#include <math.h>

/* Deterministic pseudo-random responses from a 2PL model (LCG uniform). */
static unsigned long long lcg_state = 12345;
static double lcg(void) {
  lcg_state = lcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
  return (double)(lcg_state >> 11) * (1.0 / 9007199254740992.0);
}

int main(void) {
  enum { N = 300, P = 4 };
  static double r[N * P], g[N * P];
  const double b[P] = {-1, -0.3, 0.4, 1.2};
  datamunge_stats_IrtOptions o = datamunge_stats_IrtOptions_default();
  datamunge_stats_GradedOptions go = datamunge_stats_GradedOptions_default();
  datamunge_stats_IrtFit fit = {0};
  datamunge_stats_GradedFit gfit = {0};
  datamunge_stats_IrtScore scores[3];
  double probs[3], total;
  size_t i, j;

  CHECK(o.model == DATAMUNGE_STATS_IRT_TWO_PARAMETER && isnan(o.rasch_discrimination));
  CHECK(o.quadrature_points == 21 && o.max_iterations == 500 && o.tolerance == 1e-9);
  CHECK(go.common_discrimination == 0 && go.quadrature_points == 21);

  for (i = 0; i < N; ++i) {
    /* Approximate normal ability from a sum of uniforms. */
    const double theta = (lcg() + lcg() + lcg() + lcg() - 2) * 1.7;
    for (j = 0; j < P; ++j) {
      const double pr = 1 / (1 + exp(-1.2 * (theta - b[j])));
      const double u = lcg();
      r[i * P + j] = u < pr ? 1.0 : 0.0;
      g[i * P + j] = u < pr * 0.5 ? 2.0 : u < pr ? 1.0 : 0.0;
    }
  }

  CHECK_OK(datamunge_stats_fit_irt(datamunge_cmat_f64_of(r, N, P), &o, &fit));
  CHECK(fit.converged && fit.n_items == P && fit.parameters == 2 * P && fit.n == N);
  for (j = 0; j < P; ++j) {
    CHECK_NEAR(fit.items[j].difficulty, b[j], 0.5);
    CHECK(fit.items[j].discrimination > 0.5 && fit.items[j].discrimination < 2.5);
    CHECK(fit.items[j].difficulty_se > 0 && fit.items[j].discrimination_se > 0);
  }
  CHECK_NEAR(fit.aic, -2 * fit.log_likelihood + 2 * 2 * P, 1e-9);
  CHECK_NEAR(datamunge_stats_irt_probability(&fit.items[0], fit.items[0].difficulty), 0.5, 1e-15);
  CHECK(datamunge_stats_irt_test_information(fit.items, P, 0.0) > 0);
  CHECK_OK(datamunge_stats_irt_scores(fit.items, P, fit.quadrature_points, datamunge_cmat_f64_of(r, 3, P), 0, scores));
  for (i = 0; i < 3; ++i) CHECK(isfinite(scores[i].map) && scores[i].map_se > 0 && scores[i].eap_sd > 0);
  CHECK_STATUS(datamunge_stats_irt_scores(fit.items, P, 21, datamunge_cmat_f64_of(r, 3, P - 1), 0, scores),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "irt_scores: item count differs from the fit");
  datamunge_stats_IrtFit_clear(&fit);

  /* Rasch with a fixed slope: one fewer parameter set, NaN discrimination SEs. */
  o.model = DATAMUNGE_STATS_IRT_RASCH;
  o.rasch_discrimination = 1.2;
  CHECK_OK(datamunge_stats_fit_irt(datamunge_cmat_f64_of(r, N, P), &o, &fit));
  CHECK(fit.parameters == P && isnan(fit.items[0].discrimination_se) && fit.items[0].discrimination == 1.2);
  datamunge_stats_IrtFit_clear(&fit);
  o.rasch_discrimination = -1;
  CHECK_STATUS(datamunge_stats_fit_irt(datamunge_cmat_f64_of(r, N, P), &o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_irt: the fixed discrimination must be positive");
  o = datamunge_stats_IrtOptions_default();
  CHECK_STATUS(datamunge_stats_fit_irt(datamunge_cmat_f64_of(g, N, P), &o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_irt: responses must be 0 or 1");
  CHECK_STATUS(datamunge_stats_fit_irt(datamunge_cmat_f64_of(r, 1, P), &o, &fit), DATAMUNGE_INVALID_ARGUMENT);

  /* Graded response model. */
  CHECK_OK(datamunge_stats_fit_graded_response(datamunge_cmat_f64_of(g, N, P), &go, &gfit));
  CHECK(gfit.n_items == P && gfit.parameters == 2 * P + P);
  for (j = 0; j < P; ++j) {
    CHECK(gfit.items[j].n_thresholds == 2);
    CHECK(gfit.items[j].thresholds[0] < gfit.items[j].thresholds[1]);
    CHECK(gfit.items[j].threshold_se[0] > 0);
  }
  datamunge_stats_graded_category_probabilities(&gfit.items[0], 0.3, probs);
  total = probs[0] + probs[1] + probs[2];
  CHECK_NEAR(total, 1.0, 1e-15);
  CHECK(datamunge_stats_graded_item_information(&gfit.items[0], 0.3) > 0);
  CHECK_NEAR(datamunge_stats_graded_test_information(gfit.items, P, 0.3),
             datamunge_stats_graded_item_information(&gfit.items[0], 0.3) +
                 datamunge_stats_graded_item_information(&gfit.items[1], 0.3) +
                 datamunge_stats_graded_item_information(&gfit.items[2], 0.3) +
                 datamunge_stats_graded_item_information(&gfit.items[3], 0.3),
             1e-12);
  CHECK_OK(datamunge_stats_graded_scores(gfit.items, P, gfit.quadrature_points, datamunge_cmat_f64_of(g, 3, P), 9,
                                         scores));
  for (i = 0; i < 3; ++i) CHECK(isfinite(scores[i].map) && isfinite(scores[i].eap));
  g[0] = 3;
  CHECK_STATUS(datamunge_stats_graded_scores(gfit.items, P, 21, datamunge_cmat_f64_of(g, 3, P), 0, scores),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "graded_scores: category out of range");
  datamunge_stats_GradedFit_clear(&gfit);
  /* Category 2 of item 0 now observed only via the code 3: category 2 missing. */
  CHECK_STATUS(datamunge_stats_fit_graded_response(datamunge_cmat_f64_of(g, 1, P), &go, &gfit),
               DATAMUNGE_INVALID_ARGUMENT);
  g[0] = 0.5;
  CHECK_STATUS(datamunge_stats_fit_graded_response(datamunge_cmat_f64_of(g, N, P), &go, &gfit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_graded_response: categories must be integers 0, 1, ...");
  datamunge_stats_GradedFit_clear(NULL);
  datamunge_stats_IrtFit_clear(NULL);
  return check_finish();
}
