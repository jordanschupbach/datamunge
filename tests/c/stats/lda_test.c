/* C tests for stats/lda.h. */
#include <datamunge/stats/lda.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  /* Class A at 0 and 2, class B at 4 and 6: W = 4, Sigma = 2, B = 16. */
  const double x[4] = {0, 2, 4, 6}, x2[8] = {0, 0, 2, 2, 4, 4, 6, 6}, at3[1] = {3}, priors[2] = {0.25, 0.75}, bad_priors[4] = {3, 3, -1, 2};
  const size_t cls[4] = {0, 0, 1, 1}, one[4] = {0, 0, 0, 1};
  const datamunge_text names[2] = {{"A", 1}, {"B", 1}}, preds[2] = {{"x", 1}, {"z", 1}};
  datamunge_stats_LDAFit fit = {{0}, NULL};
  const datamunge_stats_LDAModel* m;
  size_t best = 9, fitted[4];
  double post[2], disc[1], conf[4], scale;
  char* text = NULL;
  char buf[64];
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;

  CHECK_OK(datamunge_stats_lda_fit(datamunge_cmat_f64_of(x, 4, 1), cls, 2, names, false, NULL, 0, &fit));
  m = &fit.model;
  CHECK(m->classes == 2 && m->predictors == 1 && m->discriminants == 1);
  CHECK(m->priors[0] == 0.5 && m->priors[1] == 0.5);
  CHECK(m->group_means[0] == 1 && m->group_means[1] == 5 && m->overall_mean[0] == 3);
  CHECK_NEAR(m->precision_means[0], 0.5, 1e-15);
  CHECK_NEAR(m->precision_means[1], 2.5, 1e-15);
  CHECK_NEAR(m->mahalanobis_offset[1], 12.5, 1e-14);
  scale = fabs(m->scaling[0]);
  CHECK_NEAR(scale, sqrt(2.0) / 2, 1e-15);
  CHECK(m->proportion_of_trace[0] == 1);

  /* x = 3 is equidistant: tie, first class wins, posteriors one half. */
  CHECK_OK(datamunge_stats_lda_classify(m, datamunge_cmat_f64_of(at3, 1, 1), &best, post, disc));
  CHECK(best == 0);
  CHECK_NEAR(post[0], 0.5, 1e-15);
  CHECK_NEAR(disc[0], 0, 0);
  CHECK_OK(datamunge_stats_lda_classify(m, datamunge_cmat_f64_of(x, 4, 1), fitted, NULL, NULL));
  CHECK(fitted[0] == 0 && fitted[1] == 0 && fitted[2] == 1 && fitted[3] == 1);
  CHECK(datamunge_stats_lda_accuracy(cls, fitted, 4) == 1);
  CHECK(datamunge_stats_lda_accuracy(one, fitted, 4) == 0.75);
  CHECK_OK(datamunge_stats_lda_confusion(one, fitted, 4, 2, conf));
  CHECK(conf[0] == 2 && conf[1] == 1 && conf[2] == 0 && conf[3] == 1);
  CHECK_STATUS(datamunge_stats_lda_classify(m, datamunge_cmat_f64_of(x2, 4, 2), &best, NULL, NULL),
               DATAMUNGE_INVALID_ARGUMENT);

  CHECK_OK(datamunge_stats_lda_summary(m, datamunge_text_of("y ~ x"), names, preds, 1.0, 4, &text));
  CHECK(strstr(text, "Call:\nlda(formula = y ~ x)\n\nPrior probabilities of groups:\n           A           B\n"
                     "      0.5000      0.5000\n\n") == text);
  CHECK(strstr(text, "Training accuracy: 100.00%  (4 observations, 2 classes)\n") != NULL);
  CHECK(strstr(text, "Proportion of trace:\n       LD1\n    1.0000\n") != NULL);
  datamunge_free(text);
  datamunge_stats_lda_format_stat(1e7, 2, buf, sizeof buf);
  CHECK_STR(buf, "1.000e+07");
  datamunge_stats_lda_format_stat(-INFINITY, 2, buf, sizeof buf);
  CHECK_STR(buf, "-Inf");
  datamunge_stats_lda_format_stat(0, 3, buf, sizeof buf);
  CHECK_STR(buf, "0.000");

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_lda_plot_discriminants(&b, m, names, x, cls, 4, true));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.title, "Linear Discriminant Analysis") && text_is(v.y_label, "(single discriminant)"));
  /* two shaded half-planes, the boundary, then one scatter layer per class */
  CHECK(v.n_series == 5);
  CHECK(v.series[0].kind == DATAMUNGE_PLOT_KIND_POLYGON && v.series[0].color.alpha == 0.14);
  CHECK(v.series[2].kind == DATAMUNGE_PLOT_KIND_SEGMENT);
  CHECK(text_is(v.series[4].label, "B") && v.series[4].nx == 2);
  CHECK(v.settings->has_x_limits);
  CHECK_NEAR(v.settings->x_min, -0.3, 1e-15);
  CHECK_NEAR(v.settings->x_max, 6.3, 1e-15);
  CHECK_STATUS(datamunge_stats_lda_plot_decision_regions(&b, m, names, preds, x, cls, 4), DATAMUNGE_LOGIC_ERROR);
  CHECK_STR(datamunge_last_error(), "LDA::plot_decision_regions: the model must have exactly two predictors, not 1");
  datamunge_plot_RPlot_free(plot);
  datamunge_stats_LDAFit_free(&fit);
  datamunge_stats_LDAFit_free(NULL);

  CHECK_STATUS(datamunge_stats_lda_fit(datamunge_cmat_f64_of(x, 4, 1), cls, 1, names, false, NULL, 0, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LDA: response must have at least 2 distinct classes, found 1");
  CHECK_STATUS(datamunge_stats_lda_fit(datamunge_cmat_f64_of(x, 3, 1), cls, 2, names, false, NULL, 0, &fit),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "LDA: not enough observations (3) for 2 classes and 1 predictors");
  CHECK_STATUS(datamunge_stats_lda_fit(datamunge_cmat_f64_of(x, 4, 1), one, 2, names, false, NULL, 0, &fit),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "LDA: class 'B' has fewer than 2 observations");
  CHECK_STATUS(datamunge_stats_lda_fit(datamunge_cmat_f64_of(x, 4, 1), cls, 2, names, true, priors, 1, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LDA: priors size must equal the number of classes (2)");
  CHECK_STATUS(datamunge_stats_lda_fit(datamunge_cmat_f64_of(x, 4, 1), cls, 2, names, true, bad_priors, 2, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LDA: priors must sum to 1");
  CHECK_STATUS(datamunge_stats_lda_fit(datamunge_cmat_f64_of(x, 4, 1), cls, 2, names, true, bad_priors + 2, 2, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LDA: priors must be strictly positive");
  CHECK_OK(datamunge_stats_lda_fit(datamunge_cmat_f64_of(x, 4, 1), cls, 2, names, true, priors, 2, &fit));
  CHECK(fit.model.priors[1] == 0.75);
  datamunge_stats_LDAFit_free(&fit);
  {
    const double big[10] = {0, 7, 1, 7, 2, 7, 5, 7, 6, 7}; /* constant second predictor */
    const size_t c5[5] = {0, 0, 0, 1, 1};
    CHECK_STATUS(datamunge_stats_lda_fit(datamunge_cmat_f64_of(big, 5, 2), c5, 2, names, false, NULL, 0, &fit),
                 DATAMUNGE_RUNTIME_ERROR);
    CHECK(strstr(datamunge_last_error(), "pooled within-class covariance is not positive definite") != NULL);
  }
  return check_finish();
}
