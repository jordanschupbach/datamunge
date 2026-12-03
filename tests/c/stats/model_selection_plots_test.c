/* Tests for model_selection_plots.h: k-fold splits, learning/validation curves, nested
 * cross-validation, corrected comparisons, resampling figures and bias-variance. */
#include <datamunge/stats/model_selection_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/plot.h>

#include "../check.h"

#include <math.h>
#include <string.h>

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

static datamunge_plot_RPlot* fresh(datamunge_plot_PlotBuilder* b) {
  datamunge_plot_RPlot* p = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&p));
  *b = datamunge_plot_RPlot_builder(p);
  return p;
}

/* Training score = training-set size, validation score = mean test index. */
static datamunge_status fit(void* user, const size_t* tr, size_t ntr, const size_t* te, size_t nte, double out[2]) {
  size_t i;
  double s = 0;
  (void)tr;
  if (user && ntr > 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit failed");
  for (i = 0; i < nte; ++i) s += (double)te[i];
  out[0] = (double)ntr, out[1] = s / (double)nte;
  return DATAMUNGE_OK;
}

/* Validation score peaks at param 2: -(p - 2)^2. */
static datamunge_status pfit(void* user, double p, const size_t* tr, size_t ntr, const size_t* te, size_t nte, double out[2]) {
  (void)user, (void)tr, (void)te;
  out[0] = (double)ntr;
  out[1] = -(p - 2) * (p - 2) + 0.01 * (double)nte;
  return DATAMUNGE_OK;
}

static datamunge_status mean_stat(void* user, const double* x, size_t n, double* out) {
  size_t i;
  double s = 0;
  (void)user;
  for (i = 0; i < n; ++i) s += x[i];
  *out = s / (double)n;
  return DATAMUNGE_OK;
}

static void test_kfold(void) {
  size_t idx[10], off[4], seen[10] = {0}, i, f;
  CHECK_OK(datamunge_stats_kfold_indices(10, 3, 7, idx, off));
  CHECK(off[0] == 0 && off[1] == 4 && off[2] == 7 && off[3] == 10);
  for (i = 0; i < 10; ++i) seen[idx[i]]++;
  for (i = 0; i < 10; ++i) CHECK(seen[i] == 1);
  for (f = 0; f < 3; ++f)
    for (i = off[f] + 1; i < off[f + 1]; ++i) CHECK(idx[i - 1] < idx[i]);
  CHECK_STATUS(datamunge_stats_kfold_indices(3, 4, 1, idx, off), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "kfold_indices: need 2 <= k <= n");
  CHECK_STATUS(datamunge_stats_kfold_indices(3, 1, 1, idx, off), DATAMUNGE_INVALID_ARGUMENT);
}

static void test_learning_curve(void) {
  const double fr[2] = {0.5, 1.0}, bad[1] = {0.0};
  datamunge_stats_LearningCurve c;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot* p;
  datamunge_stats_LearningCurveView view;
  int dummy = 1;
  CHECK_OK(datamunge_stats_learning_curve(10, fit, NULL, fr, 2, 2, 3, &c));
  CHECK(c.count == 2 && c.folds == 2);
  /* 5 training rows per fold: ceil(2.5) = 3, then 5. */
  CHECK(c.sizes[0] == 3 && c.sizes[1] == 5);
  CHECK(c.train[0] == 3 && c.train[1] == 3 && c.train_sd[0] == 0);
  CHECK(fabs(c.valid_mean[0] - 4.5) < 1e-12);
  p = fresh(&b);
  view.sizes = datamunge_cvec_f64_of(c.sizes, 2), view.train_mean = datamunge_cvec_f64_of(c.train_mean, 2);
  view.train_sd = datamunge_cvec_f64_of(c.train_sd, 2), view.valid_mean = datamunge_cvec_f64_of(c.valid_mean, 2);
  view.valid_sd = datamunge_cvec_f64_of(c.valid_sd, 2);
  CHECK_OK(datamunge_stats_plot_learning_curve(&b, &view, datamunge_text_of("Acc")));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.title, "Learning curve") && text_is(v.y_label, "Acc") && text_is(v.x_label, "Training-set size"));
  CHECK(v.n_series == 6 && v.n_legend == 2 && text_is(v.legend_labels[1], "validation"));
  view.valid_sd = datamunge_cvec_f64_of(c.valid_sd, 1);
  CHECK_STATUS(datamunge_stats_plot_learning_curve(&b, &view, datamunge_text_of("")), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_learning_curve: one SD per mean");
  datamunge_plot_RPlot_free(p);
  datamunge_stats_LearningCurve_free(&c);

  CHECK_OK(datamunge_stats_learning_curve(10, fit, NULL, NULL, 0, 5, 1, &c));
  CHECK(c.count == 10 && c.sizes[9] == 8);
  datamunge_stats_LearningCurve_free(&c);
  CHECK_STATUS(datamunge_stats_learning_curve(10, fit, NULL, bad, 1, 2, 1, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "learning_curve: fractions must lie in (0, 1]");
  CHECK_STATUS(datamunge_stats_learning_curve(10, fit, &dummy, fr, 2, 2, 1, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit failed");
}

static void test_validation_curve(void) {
  const double params[4] = {0.5, 1.9, 2.0, 3.0};
  datamunge_stats_ValidationCurveOptions o = datamunge_stats_ValidationCurveOptions_default();
  datamunge_stats_ValidationCurve c;
  datamunge_stats_ValidationCurveView view;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot* p;
  CHECK(o.folds == 5 && o.seed == 1 && !o.lower_is_better && o.larger_is_simpler);
  o.folds = 4;
  CHECK_OK(datamunge_stats_validation_curve(12, params, 4, pfit, NULL, &o, &c));
  CHECK(c.count == 4 && c.best == 2);
  CHECK(c.valid_se[2] == 0);
  CHECK(c.one_se == 2);
  CHECK(c.train_mean[0] == 9);
  p = fresh(&b);
  view.params = datamunge_cvec_f64_of(c.params, 4), view.train_mean = datamunge_cvec_f64_of(c.train_mean, 4);
  view.valid_mean = datamunge_cvec_f64_of(c.valid_mean, 4), view.valid_se = datamunge_cvec_f64_of(c.valid_se, 4);
  view.best = c.best, view.one_se = c.one_se;
  CHECK_OK(datamunge_stats_plot_validation_curve(&b, &view, datamunge_text_of("lambda"), true));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_legend == 4 && text_is(v.legend_labels[1], "validation \xc2\xb1 SE") && text_is(v.legend_labels[2], "best: 2"));
  CHECK(text_is(v.legend_labels[3], "one-SE: 2"));
  CHECK(v.n_x_tick_labels == 3 && text_is(v.x_tick_labels[0], "0.1") && text_is(v.x_tick_labels[2], "10"));
  CHECK(v.n_ablines == 2);
  view.best = 9;
  CHECK_STATUS(datamunge_stats_plot_validation_curve(&b, &view, datamunge_text_of(""), false), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(p);
  datamunge_stats_ValidationCurve_free(&c);
  {
    const double neg[2] = {-1, 1};
    view.params = datamunge_cvec_f64_of(neg, 2), view.best = 0, view.one_se = 0;
    p = fresh(&b);
    CHECK_STATUS(datamunge_stats_plot_validation_curve(&b, &view, datamunge_text_of(""), true), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "log axis needs positive parameter values");
    datamunge_plot_RPlot_free(p);
  }
  CHECK_STATUS(datamunge_stats_validation_curve(12, params, 0, pfit, NULL, NULL, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "validation_curve: need at least one parameter value");
}

static void test_fold_and_grid(void) {
  const double a[3] = {0.8, 0.9, 1.0}, bb[3] = {0.5, 0.7, 0.6}, c3[2] = {1, 2};
  const datamunge_cvec_f64 scores[2] = {{a, 3, 1}, {bb, 3, 1}}, uneven[2] = {{a, 3, 1}, {c3, 2, 1}};
  const datamunge_text names[2] = {{"A", 1}, {"B", 1}};
  const double xv[3] = {1, 10, 100}, yv[2] = {0.1, 1};
  const double r0[3] = {0.1, 0.5, 0.9}, r1[3] = {0.9, 0.2, 0.3};
  const datamunge_cvec_f64 grid[2] = {{r0, 3, 1}, {r1, 3, 1}};
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot* p = fresh(&b);
  CHECK_OK(datamunge_stats_plot_fold_scores(&b, scores, 2, names, 2, datamunge_text_of("acc")));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_x_tick_labels == 2 && text_is(v.x_tick_labels[0], "A (0.900)") && text_is(v.x_tick_labels[1], "B (0.600)"));
  CHECK(text_is(v.title, "Cross-validation scores by fold"));
  CHECK(v.settings->has_x_limits && fabs(v.settings->x_max - 1.6) < 1e-12);
  CHECK_STATUS(datamunge_stats_plot_fold_scores(&b, uneven, 2, names, 2, datamunge_text_of("")), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_fold_scores: models need equal fold counts");
  CHECK_STATUS(datamunge_stats_plot_fold_scores(&b, scores, 2, names, 1, datamunge_text_of("")), DATAMUNGE_INVALID_ARGUMENT);
  {
    datamunge_cvec_f64 strided[2];
    strided[0] = scores[0], strided[1] = scores[1], strided[1].stride = 2;
    CHECK_STATUS(datamunge_stats_plot_fold_scores(&b, strided, 2, names, 2, datamunge_text_of("")), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "model_selection_plots: vector views must be contiguous (stride 1)");
  }
  datamunge_plot_RPlot_free(p);

  p = fresh(&b);
  CHECK_OK(datamunge_stats_plot_hyperparameter_grid(&b, xv, 3, yv, 2, grid, 2, datamunge_text_of("C"),
                                                    datamunge_text_of("gamma"), false));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.subtitle, "best 0.9 at C = 100, gamma = 0.1; 2 cells tie"));
  datamunge_plot_RPlot_free(p);
  p = fresh(&b);
  CHECK_OK(datamunge_stats_plot_hyperparameter_grid(&b, xv, 3, yv, 2, grid, 2, datamunge_text_of("C"),
                                                    datamunge_text_of("gamma"), true));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.subtitle, "best 0.1 at C = 1, gamma = 0.1"));
  CHECK_STATUS(datamunge_stats_plot_hyperparameter_grid(&b, xv, 3, yv, 1, grid, 2, datamunge_text_of(""), datamunge_text_of(""),
                                                        true),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_hyperparameter_grid: one row per y value");
  CHECK_STATUS(datamunge_stats_plot_hyperparameter_grid(&b, xv, 2, yv, 2, grid, 2, datamunge_text_of(""), datamunge_text_of(""),
                                                        true),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_hyperparameter_grid: one column per x value");
  datamunge_plot_RPlot_free(p);
}

static void test_history_and_trials(void) {
  const double s[4] = {0.3, 0.5, 0.4, 0.9};
  const double t0[2] = {1, 10}, t1[2] = {2, 20}, t2[2] = {3, 30};
  const datamunge_cvec_f64 params[3] = {{t0, 2, 1}, {t1, 2, 1}, {t2, 2, 1}};
  const datamunge_text names[2] = {{"depth", 5}, {"leaves", 6}};
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot* p = fresh(&b);
  CHECK_OK(datamunge_stats_plot_search_history(&b, s, 4, false));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 2 && text_is(v.series[1].label, "best so far"));
  CHECK(v.series[1].ny >= 4 && v.series[1].y[0] == 0.3 && v.series[1].y[v.series[1].ny - 1] == 0.9);
  CHECK_STATUS(datamunge_stats_plot_search_history(&b, s, 0, false), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_search_history: no trials");
  datamunge_plot_RPlot_free(p);

  p = fresh(&b);
  CHECK_OK(datamunge_stats_plot_trials_parallel(&b, params, 3, names, 2, s, 3));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_x_tick_labels == 3 && text_is(v.x_tick_labels[2], "score"));
  CHECK(!v.settings->show_grid);
  CHECK(text_is(v.title, "Search trials in parallel coordinates"));
  CHECK_STATUS(datamunge_stats_plot_trials_parallel(&b, params, 3, names, 1, s, 3), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_trials_parallel: one value per hyperparameter");
  CHECK_STATUS(datamunge_stats_plot_trials_parallel(&b, params, 3, names, 2, s, 2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_trials_parallel: one score per trial");
  datamunge_plot_RPlot_free(p);
}

static void test_nested(void) {
  const double params[3] = {1, 2, 4};
  datamunge_stats_NestedCv r;
  datamunge_stats_NestedCvView view;
  datamunge_cvec_f64 rows[3];
  datamunge_plot_PlotBuilder bl, br;
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot *pl, *pr;
  size_t o;
  CHECK_OK(datamunge_stats_nested_cross_validation(15, params, 3, pfit, NULL, 3, 2, false, 5, &r));
  CHECK(r.outer == 3 && r.count == 3);
  for (o = 0; o < 3; ++o) CHECK(r.selected[o] == 2);
  CHECK(fabs(r.outer_score[0] - 0.05) < 1e-12);
  for (o = 0; o < 3; ++o) rows[o] = datamunge_cvec_f64_of(r.inner_mean + o * 3, 3);
  view.outer_score = datamunge_cvec_f64_of(r.outer_score, 3), view.selected = datamunge_cvec_f64_of(r.selected, 3);
  view.inner_mean = rows, view.n_inner_mean = 3, view.params = datamunge_cvec_f64_of(r.params, 3);
  pl = fresh(&bl), pr = fresh(&br);
  CHECK_OK(datamunge_stats_plot_nested_cv(&bl, &br, &view, datamunge_text_of("alpha"), false));
  datamunge_plot_RPlot_view(pl, &v);
  CHECK(text_is(v.title, "Outer-fold scores") && text_is(v.subtitle, "mean 0.05 \xc2\xb1 0 (SE)"));
  CHECK(v.n_x_tick_labels == 3 && text_is(v.x_tick_labels[2], "fold 3"));
  datamunge_plot_RPlot_view(pr, &v);
  CHECK(text_is(v.x_label, "alpha") && v.n_series == 6);
  r.selected[1] = 3;
  CHECK_STATUS(datamunge_stats_plot_nested_cv(&bl, &br, &view, datamunge_text_of("alpha"), false), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(pl);
  datamunge_plot_RPlot_free(pr);
  datamunge_stats_NestedCv_free(&r);
  CHECK_STATUS(datamunge_stats_nested_cross_validation(15, params, 0, pfit, NULL, 3, 2, false, 5, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nested_cross_validation: need candidate values");
  CHECK_STATUS(datamunge_stats_nested_cross_validation(4, params, 3, pfit, NULL, 2, 3, false, 5, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "kfold_indices: need 2 <= k <= n");
}

static void test_comparison(void) {
  const double a[4] = {1, 2, 3, 5}, b[4] = {0, 1, 2, 3};
  const datamunge_cvec_f64 scores[2] = {{a, 4, 1}, {b, 4, 1}};
  const datamunge_text names[2] = {{"new", 3}, {"base", 4}};
  datamunge_stats_ModelComparison c;
  datamunge_plot_PlotBuilder pb;
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot* p;
  CHECK_OK(datamunge_stats_corrected_comparison(a, 4, b, 4, 0.25, 0.95, &c));
  CHECK(fabs(c.mean_difference - 1.25) < 1e-12);
  CHECK(fabs(c.standard_error - sqrt(0.5 * 0.25)) < 1e-12);
  CHECK(c.lower < c.mean_difference && c.upper > c.mean_difference && c.p_value > 0 && c.p_value < 0.05);
  CHECK_OK(datamunge_stats_corrected_comparison(a, 4, a, 4, 0.25, 0.95, &c));
  CHECK(c.p_value == 1.0);
  CHECK_STATUS(datamunge_stats_corrected_comparison(a, 1, b, 1, 0.25, 0.95, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "corrected_comparison: need at least two paired folds");
  p = fresh(&pb);
  CHECK_OK(datamunge_stats_plot_model_comparison(&pb, scores, 2, names, 2, 1, 0.25));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.x_label, "Score difference from base"));
  CHECK(v.n_y_tick_labels == 1 && strncmp(v.y_tick_labels[0].data, "new (p = ", 9) == 0);
  CHECK(v.n_series == 2 && v.series[0].color.g == 163);
  CHECK_STATUS(datamunge_stats_plot_model_comparison(&pb, scores, 2, names, 2, 2, 0.25), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_model_comparison: bad names or reference");
  datamunge_plot_RPlot_free(p);
}

static void test_resampling_plots(void) {
  double reps[100], nul[200];
  size_t i;
  datamunge_stats_BootstrapPlotView bv;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot* p;
  for (i = 0; i < 100; ++i) reps[i] = (double)(i % 10);
  for (i = 0; i < 200; ++i) nul[i] = (double)i / 100.0 - 1.0;
  memset(&bv, 0, sizeof bv);
  bv.replicates = reps, bv.n_replicates = 100, bv.estimate = 4.5, bv.bias = 0.1, bv.standard_error = 2.9;
  bv.confidence_level = 0.95;
  bv.percentile[0] = 0, bv.percentile[1] = 9, bv.basic[0] = 0.5, bv.basic[1] = 8.5;
  bv.has_studentized = true, bv.studentized[0] = 1, bv.studentized[1] = 8;
  p = fresh(&b);
  CHECK_OK(datamunge_stats_plot_bootstrap(&b, &bv, datamunge_text_of("mean")));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.title, "Bootstrap distribution (B = 100)"));
  CHECK(text_is(v.subtitle, "estimate 4.5, bias 0.1, SE 2.9, 95% intervals"));
  CHECK(v.n_legend == 5 && text_is(v.legend_labels[0], "percentile: [0, 9]") && text_is(v.legend_labels[4], "studentized: [1, 8]"));
  CHECK(v.n_series == 10 + 5);
  bv.n_replicates = 0;
  CHECK_STATUS(datamunge_stats_plot_bootstrap(&b, &bv, datamunge_text_of("")), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_bootstrap: no replicates");
  datamunge_plot_RPlot_free(p);

  p = fresh(&b);
  CHECK_OK(datamunge_stats_plot_permutation_null(&b, nul, 200, 0.8, 0.0, 0.03, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED,
                                                 datamunge_text_of("t")));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.subtitle, "observed 0.8, p = 0.03 from 200 permutations"));
  CHECK(v.n_ablines == 2 && v.n_series == 14);
  CHECK(v.series[0].color.r == 248 && v.series[13].color.r == 248 && v.series[6].color.r == 191);
  datamunge_plot_RPlot_free(p);
  p = fresh(&b);
  CHECK_OK(datamunge_stats_plot_permutation_null(&b, nul, 200, 0.8, 0.0, 0.03, DATAMUNGE_STATS_ALTERNATIVE_LESS,
                                                 datamunge_text_of("t")));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_ablines == 1 && v.series[0].color.r == 248 && v.series[13].color.r == 191);
  CHECK_STATUS(datamunge_stats_plot_permutation_null(&b, nul, 0, 0, 0, 0, DATAMUNGE_STATS_ALTERNATIVE_LESS, datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(p);
}

static void test_jackknife(void) {
  const double data[6] = {1, 2, 3, 4, 5, 30};
  const double probs[3] = {0.1, 0.5, 0.9};
  datamunge_stats_JackAfterBoot r;
  datamunge_stats_JackAfterBootView view;
  datamunge_cvec_f64 rows[3];
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot* p;
  size_t q;
  CHECK_OK(datamunge_stats_jackknife_after_bootstrap(data, 6, mean_stat, NULL, 200, 3, probs, 3, &r));
  CHECK(r.count == 3 && r.n == 6);
  CHECK(r.influence[5] > 2 && r.influence[0] < 0);
  CHECK(r.overall[0] <= r.overall[1] && r.overall[1] <= r.overall[2]);
  for (q = 0; q < 3; ++q) CHECK(isfinite(r.quantiles[q * 6 + 5]));
  for (q = 0; q < 3; ++q) rows[q] = datamunge_cvec_f64_of(r.quantiles + q * 6, 6);
  view.probabilities = datamunge_cvec_f64_of(r.probabilities, 3), view.influence = datamunge_cvec_f64_of(r.influence, 6);
  view.quantiles = rows, view.n_quantiles = 3, view.overall = datamunge_cvec_f64_of(r.overall, 3);
  p = fresh(&b);
  CHECK_OK(datamunge_stats_plot_jackknife_after_bootstrap(&b, &view));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.subtitle, "quantiles (10, 50, 90%) of the centred replicates omitting each observation"));
  CHECK(text_is(v.y_label, "Replicate \xe2\x88\x92 estimate"));
  CHECK(v.n_ablines == 3);
  view.n_quantiles = 2;
  CHECK_STATUS(datamunge_stats_plot_jackknife_after_bootstrap(&b, &view), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(p);
  datamunge_stats_JackAfterBoot_free(&r);
  CHECK_STATUS(datamunge_stats_jackknife_after_bootstrap(data, 2, mean_stat, NULL, 200, 3, probs, 3, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "jackknife_after_bootstrap: need at least three observations");
  CHECK_STATUS(datamunge_stats_jackknife_after_bootstrap(data, 6, mean_stat, NULL, 0, 3, probs, 3, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "jackknife_after_bootstrap: need at least one resample");
}

static void test_stability(void) {
  /* 3 levels x 2 features, levels given out of order. */
  const double freq[6] = {0.9, 0.1, 0.2, 0.0, 0.5, 0.05};
  const double levels[3] = {1.0, 0.01, 0.1}, maxf[2] = {0.9, 0.1};
  const datamunge_text names[2] = {{"age", 3}, {"bmi", 3}};
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot* p = fresh(&b);
  CHECK_OK(datamunge_stats_plot_stability_path(&b, datamunge_cmat_f64_of(freq, 3, 2), levels, 3, maxf, 2, names, 2, 0.8, true));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.subtitle, "1 of 2 features reach the threshold 0.8"));
  CHECK(v.n_legend == 1 && text_is(v.legend_labels[0], "age"));
  CHECK(v.n_series == 2 && v.series[1].ny == 3 && v.series[1].y[0] == 0.2 && v.series[1].y[2] == 0.9);
  CHECK(v.n_x_tick_labels == 3 && text_is(v.x_tick_labels[0], "0.01"));
  datamunge_plot_RPlot_free(p);
  p = fresh(&b);
  CHECK_OK(datamunge_stats_plot_stability_path(&b, datamunge_cmat_f64_of(freq, 3, 2), levels, 3, maxf, 2, NULL, 0, 0.05, false));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_legend == 2 && text_is(v.legend_labels[1], "x2"));
  CHECK_STATUS(datamunge_stats_plot_stability_path(&b, datamunge_cmat_f64_of(freq, 3, 2), levels, 3, maxf, 2, names, 1, 0.5, false),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_stability_path: one name per feature");
  datamunge_plot_RPlot_free(p);
}

static void test_bias_variance(void) {
  const double truth[2] = {0, 1};
  const double p0[2] = {0, 0}, p1[2] = {2, 2}, q0[2] = {0, 1}, q1[2] = {0, 1}, bad[1] = {0};
  const datamunge_cvec_f64 preds[4] = {{p0, 2, 1}, {p1, 2, 1}, {q0, 2, 1}, {q1, 2, 1}};
  const datamunge_cvec_f64 badp[2] = {{p0, 2, 1}, {bad, 1, 1}};
  const size_t counts[2] = {2, 2}, one[1] = {1};
  const double cx[2] = {1, 2};
  datamunge_stats_BiasVariance r;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot* p;
  CHECK_OK(datamunge_stats_bias_variance(truth, 2, preds, counts, 2, 0.5, &r));
  CHECK(r.count == 2 && r.noise == 0.5);
  /* Complexity 0: mean prediction 1 everywhere -> bias2 = (1 + 0)/2; variance 1 per point. */
  CHECK(fabs(r.bias2[0] - 0.5) < 1e-12 && fabs(r.variance[0] - 1.0) < 1e-12 && fabs(r.error[0] - 2.0) < 1e-12);
  CHECK(r.bias2[1] == 0 && r.variance[1] == 0 && r.error[1] == 0.5);
  p = fresh(&b);
  CHECK_OK(datamunge_stats_plot_bias_variance(&b, cx, 2, datamunge_cvec_f64_of(r.bias2, 2), datamunge_cvec_f64_of(r.variance, 2),
                                              datamunge_cvec_f64_of(r.error, 2), r.noise, datamunge_text_of("degree")));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.subtitle, "smallest expected error 0.5 at degree = 2"));
  CHECK(text_is(v.title, "Bias\xe2\x80\x93variance decomposition") && v.n_series == 4);
  CHECK_STATUS(datamunge_stats_plot_bias_variance(&b, cx, 1, datamunge_cvec_f64_of(r.bias2, 2),
                                                  datamunge_cvec_f64_of(r.variance, 2), datamunge_cvec_f64_of(r.error, 2), 0,
                                                  datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_bias_variance: one complexity per entry");
  datamunge_plot_RPlot_free(p);
  datamunge_stats_BiasVariance_free(&r);
  CHECK_STATUS(datamunge_stats_bias_variance(truth, 0, preds, counts, 2, 0.5, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bias_variance: no test points");
  CHECK_STATUS(datamunge_stats_bias_variance(truth, 2, preds, one, 1, 0.5, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bias_variance: need at least two replicates per complexity");
  CHECK_STATUS(datamunge_stats_bias_variance(truth, 2, badp, counts, 1, 0.5, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bias_variance: one prediction per test point");
}

int main(void) {
  test_kfold();
  test_learning_curve();
  test_validation_curve();
  test_fold_and_grid();
  test_history_and_trials();
  test_nested();
  test_comparison();
  test_resampling_plots();
  test_jackknife();
  test_stability();
  test_bias_variance();
  return check_finish();
}
