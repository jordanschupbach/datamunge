#include <datamunge/stats/naive_bayes_classifier.h>

#include "../check.h"

/** @brief Borrows test coordinates from a packed two-column matrix. */
static datamunge_status coordinates(size_t row, void* user, double* x, double* y, bool* present) {
  const double* xy = user;
  *x = xy[2 * row];
  *y = xy[2 * row + 1];
  *present = true;
  return DATAMUNGE_OK;
}

/** @brief Mixed Gaussian and categorical evidence, leave-one-out and error paths. */
static void mixed_fit(void) {
  double x[] = {-2, 0, -1, 0, 1, 1, 2, 1};
  const size_t y[] = {1, 1, 0, 0}, levels[] = {0, 2};
  datamunge_stats_NaiveBayesClassifier* model = NULL;
  const datamunge_cmat_f64 features = datamunge_cmat_f64_of(x, 4, 2);
  const datamunge_cvec_sz labels = {y + 3, 4, -1};
  const datamunge_cvec_sz counts = datamunge_cvec_sz_of(levels, 2);
  CHECK_OK(datamunge_stats_NaiveBayesClassifier_fit(features, labels, counts, 2, NULL, &model));
  if (!model) return;
  const datamunge_stats_NaiveBayesTraining fit = datamunge_stats_NaiveBayesClassifier_training(model);
  CHECK(fit.priors.size == 2 && fit.priors.data[0] == 0.5 && fit.priors.data[1] == 0.5);
  CHECK(fit.fitted.size == 4 && fit.loo_fitted.size == 4);
  CHECK(fit.fitted.data[0] == 0 && fit.fitted.data[3] == 1);
  CHECK(fit.loo_fitted.data[0] == 1 && fit.loo_fitted.data[3] == 0);
  double confusion[4] = {1, 1, 1, 1};
  CHECK_OK(datamunge_stats_NaiveBayesClassifier_confusion_matrix(model, datamunge_mat_f64_of(confusion, 2, 2)));
  CHECK(confusion[0] == 2 && confusion[1] == 0 && confusion[2] == 0 && confusion[3] == 2);
  CHECK_NEAR(fit.variance_floor, 2.5e-9, 1e-23);
  CHECK(datamunge_stats_NaiveBayesClassifier_accuracy(model, 0) == 1.0);
  CHECK(datamunge_stats_NaiveBayesClassifier_accuracy(model, 1) == 0.0);
  /* A deleted class now has one value and a very small variance floor. */
  for (size_t deleted = 0; deleted < 4; ++deleted) {
    double subset[6];
    size_t subset_labels[3], count = 0;
    for (size_t i = 0; i < 4; ++i) {
      if (i == deleted) continue;
      subset[2 * count] = x[2 * i];
      subset[2 * count + 1] = x[2 * i + 1];
      subset_labels[count++] = datamunge_cvec_sz_get(labels, i);
    }
    datamunge_stats_NaiveBayesClassifier* refit = NULL;
    CHECK_OK(datamunge_stats_NaiveBayesClassifier_fit(datamunge_cmat_f64_of(subset, 3, 2),
        datamunge_cvec_sz_of(subset_labels, 3), counts, 2, NULL, &refit));
    if (!refit) continue;
    size_t guess = SIZE_MAX;
    CHECK_OK(datamunge_stats_NaiveBayesClassifier_predict(refit, datamunge_cmat_f64_of(x + 2 * deleted, 1, 2),
        (datamunge_mat_f64){0}, datamunge_vec_sz_of(&guess, 1)));
    CHECK(guess == fit.loo_fitted.data[deleted]);
    datamunge_stats_NaiveBayesClassifier_free(refit);
  }

  datamunge_stats_NaiveBayesParameter param = {0};
  CHECK_OK(datamunge_stats_NaiveBayesClassifier_parameter(model, 0, 0, 0, &param));
  CHECK(param.count == 2 && param.mean == -1.5);
  CHECK_NEAR(param.sd, sqrt(0.25 + fit.variance_floor), 1e-15);
  CHECK_OK(datamunge_stats_NaiveBayesClassifier_parameter(model, 1, 0, 0, &param));
  CHECK(param.count == 2 && param.probability == 0.75);
  CHECK_OK(datamunge_stats_NaiveBayesClassifier_parameter(model, 1, 0, 1, &param));
  CHECK(param.count == 0 && param.probability == 0.25);
  CHECK_STATUS(datamunge_stats_NaiveBayesClassifier_parameter(model, 1, 0, 2, &param), DATAMUNGE_INVALID_ARGUMENT);

  double probability[8], evidence[10];
  size_t predicted[4];
  CHECK_OK(datamunge_stats_NaiveBayesClassifier_predict(model, features, (datamunge_mat_f64){probability, 4, 2, 1, 4},
      datamunge_vec_sz_of(predicted, 4)));
  CHECK(predicted[0] == 0 && predicted[1] == 0 && predicted[2] == 1 && predicted[3] == 1);
  CHECK_NEAR(probability[0] + probability[4], 1.0, 1e-15);
  CHECK_OK(datamunge_stats_NaiveBayesClassifier_posterior_terms(model, datamunge_cvec_f64_of(x, 2),
      datamunge_mat_f64_of(evidence, 5, 2)));
  CHECK(evidence[0] == log(0.5) && evidence[1] == log(0.5));
  CHECK(evidence[4] == log(0.75) && evidence[5] == log(0.25));
  CHECK(evidence[8] == probability[0] && evidence[9] == probability[4]);
  x[1] = 0.5;
  CHECK_STATUS(datamunge_stats_NaiveBayesClassifier_predict(model, features, (datamunge_mat_f64){0},
      datamunge_vec_sz_of(predicted, 4)), DATAMUNGE_INVALID_ARGUMENT);
  x[1] = 0;

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (plot) {
    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
    const datamunge_text classes[] = {datamunge_text_of("low"), datamunge_text_of("high")};
    const datamunge_text names[] = {datamunge_text_of("x"), datamunge_text_of("z")};
    CHECK_STATUS(datamunge_stats_NaiveBayesClassifier_plot_decision_regions(model, 0, 1, names, classes, 12, NULL, &builder),
                 DATAMUNGE_INVALID_ARGUMENT);
    predicted[0] = 1;
    const datamunge_stats_NaiveBayesScatter scatter = {labels, datamunge_cvec_sz_of(predicted, 4),
        classes, 2, coordinates, x, names[0], names[1]};
    CHECK_OK(datamunge_stats_NaiveBayesClassifier_plot_classification(&scatter, &builder));
    datamunge_plot_PlotView view;
    datamunge_plot_RPlot_view(plot, &view);
    CHECK(view.n_series == 3);
    if (view.n_series == 3) CHECK(view.series[2].nx == 1);
    datamunge_plot_RPlot_free(plot);
  }
  datamunge_stats_NaiveBayesClassifier_free(model);
}

/** @brief Unsmoothed categories with a deleted singleton and an impossible posterior. */
static void singleton_and_impossible(void) {
  const double x[] = {-1, 0, 0};
  const size_t y[] = {1, 0, 0}, levels[] = {3};
  const double priors[] = {0.75, 0.25};
  datamunge_stats_NaiveBayesClassifierOptions options = datamunge_stats_NaiveBayesClassifierOptions_default();
  CHECK(options.laplace_smoothing == 1.0 && options.var_smoothing == 1e-9);
  options.laplace_smoothing = 0.0;
  options.priors = datamunge_cvec_f64_of(priors, 2);
  datamunge_stats_NaiveBayesClassifier* model = NULL;
  const datamunge_cvec_sz truth = datamunge_cvec_sz_of(y, 3), counts = datamunge_cvec_sz_of(levels, 1);
  CHECK_STATUS(datamunge_stats_NaiveBayesClassifier_fit(datamunge_cmat_f64_of(x, 3, 1), truth, counts, 2,
      &options, &model), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(!model);
  const double valid[] = {1, 0, 0};
  CHECK_OK(datamunge_stats_NaiveBayesClassifier_fit(datamunge_cmat_f64_of(valid, 3, 1), truth, counts, 2,
      &options, &model));
  if (!model) return;
  const datamunge_stats_NaiveBayesTraining fit = datamunge_stats_NaiveBayesClassifier_training(model);
  CHECK(fit.priors.data[0] == 0.75 && fit.loo_fitted.data[0] == 0 && fit.fitted.data[0] == 1);
  CHECK(fit.variance_floor == 0.0);
  double p[2];
  size_t predicted;
  const double unseen[] = {2};
  CHECK_OK(datamunge_stats_NaiveBayesClassifier_predict(model, datamunge_cmat_f64_of(unseen, 1, 1),
      datamunge_mat_f64_of(p, 1, 2), datamunge_vec_sz_of(&predicted, 1)));
  CHECK(isnan(p[0]) && isnan(p[1]) && predicted == 0);
  datamunge_stats_NaiveBayesClassifier_free(model);
}

int main(void) {
  mixed_fit();
  singleton_and_impossible();
  return check_finish();
}
