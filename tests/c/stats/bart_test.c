/* C tests for stats/bart (fit, reproducibility, predictions and diagnostics). */
#include <datamunge/stats/bart.h>

#include "../check.h"

#include <math.h>

int main(void) {
  datamunge_stats_BARTOptions o = datamunge_stats_BARTOptions_default();
  datamunge_stats_BART *      a = NULL, *b = NULL;
  double                      x[60], y[60], q[2] = {1.0, 5.0}, pred[2], mean[2], lo[2], hi[2], draws[40], splits[20];
  size_t                      i, leaves[100];

  CHECK(o.num_trees == 40 && o.draws == 300 && o.max_depth == 6 && o.seed == 42 && !o.has_fixed_noise_sd);
  /* A step function: y = 0 below 3, 10 above, with small deterministic jitter. */
  for (i = 0; i < 60; ++i) {
    x[i] = (double)i / 10.0;
    y[i] = (x[i] < 3 ? 0.0 : 10.0) + 0.01 * (double)(i % 3);
  }
  o.num_trees = 5;
  o.warmup    = 30;
  o.draws     = 20;
  CHECK_OK(datamunge_stats_BART_fit(datamunge_cmat_f64_of(x, 60, 1), y, 60, &o, &a));
  CHECK(datamunge_stats_BART_draws(a) == 20 && datamunge_stats_BART_features(a) == 1 && datamunge_stats_BART_trees(a) == 5);
  CHECK_OK(datamunge_stats_BART_predict(a, datamunge_cmat_f64_of(q, 2, 1), pred));
  CHECK(fabs(pred[0]) < 1.5 && fabs(pred[1] - 10) < 1.5);
  CHECK_OK(datamunge_stats_BART_predict_interval(a, datamunge_cmat_f64_of(q, 2, 1), 0.9,
                                                 DATAMUNGE_STATS_BART_NEW_OBSERVATION, 1, mean, lo, hi));
  CHECK(mean[0] == pred[0] && lo[0] <= mean[0] && mean[0] <= hi[0] && lo[1] < hi[1]);
  CHECK_OK(datamunge_stats_BART_posterior_draws(a, datamunge_cmat_f64_of(q, 2, 1), draws));
  {
    double s = 0;
    for (i = 0; i < 20; ++i) s += draws[2 * i];
    CHECK_NEAR(s / 20, pred[0], 1e-12);
  }
  datamunge_stats_BART_tree_leaf_counts(a, leaves);
  datamunge_stats_BART_variable_split_counts(a, splits);
  CHECK(leaves[0] >= 1 && splits[0] == (double)(leaves[0] + leaves[1] + leaves[2] + leaves[3] + leaves[4] - 5));
  CHECK(datamunge_stats_BART_structure_acceptance_rate(a) > 0 && datamunge_stats_BART_noise_sd_draws(a)[0] > 0);

  /* The same seed reproduces the chain. */
  CHECK_OK(datamunge_stats_BART_fit(datamunge_cmat_f64_of(x, 60, 1), y, 60, &o, &b));
  CHECK(datamunge_stats_BART_noise_sd_draws(b)[19] == datamunge_stats_BART_noise_sd_draws(a)[19]);
  datamunge_stats_BART_free(b);

  /* Fixed noise: every draw reports it. */
  o.has_fixed_noise_sd = 1;
  o.fixed_noise_sd     = 0.25;
  CHECK_OK(datamunge_stats_BART_fit(datamunge_cmat_f64_of(x, 60, 1), y, 60, &o, &b));
  CHECK(datamunge_stats_BART_noise_sd_draws(b)[7] == 0.25);
  datamunge_stats_BART_free(b);

  CHECK_STATUS(datamunge_stats_BART_predict(a, datamunge_cmat_f64_of(q, 1, 2), pred), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BART: invalid predictor feature count");
  CHECK_STATUS(datamunge_stats_BART_predict_interval(a, datamunge_cmat_f64_of(q, 2, 1), 1.0,
                                                     DATAMUNGE_STATS_BART_MEAN_RESPONSE, 1, mean, lo, hi),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BART: invalid interval probability or target");
  o.max_depth = 13;
  CHECK_STATUS(datamunge_stats_BART_fit(datamunge_cmat_f64_of(x, 60, 1), y, 60, &o, &b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BART: invalid sampler or prior options");
  o.max_depth = 6;
  CHECK_STATUS(datamunge_stats_BART_fit(datamunge_cmat_f64_of(x, 60, 1), y, 59, &o, &b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BART: training response must be finite and match the predictor rows");
  datamunge_stats_BART_free(a);
  return check_finish();
}
