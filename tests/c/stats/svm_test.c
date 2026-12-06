#include <datamunge/stats/svm.h>

#include "../check.h"

/** @brief Checks a hard-margin linear fit, dense training and sparse prediction diagnostics. */
static void linear_fit(void) {
  const double x[] = {-2, -1, 1, 2};
  const size_t y[] = {1, 1, 0, 0};
  const datamunge_cmat_f64 features = datamunge_cmat_f64_of(x, 4, 1);
  const datamunge_cvec_sz labels = {y + 3, 4, -1};
  datamunge_stats_SVMOptions options = datamunge_stats_SVMOptions_default();
  CHECK(options.kernel == DATAMUNGE_STATS_SVM_RADIAL && options.scale && options.max_passes == 50);
  options.kernel = DATAMUNGE_STATS_SVM_LINEAR;
  options.scale = 0;
  datamunge_stats_SVM* model = NULL;
  CHECK_OK(datamunge_stats_SVM_fit(features, labels, 2, &options, &model));
  if (!model) return;
  const datamunge_stats_SVMTraining fit = datamunge_stats_SVM_training(model);
  CHECK(fit.pair_count == 1 && fit.fitted.size == 4 && fit.gamma == 1.0);
  CHECK(fit.support_count == 2 && fit.support_per_class.data[0] == 1 && fit.support_per_class.data[1] == 1);
  CHECK(datamunge_stats_SVM_training_accuracy(model) == 1.0);

  double gram[16], confusion[4];
  CHECK_OK(datamunge_stats_SVM_kernel_matrix(model, (datamunge_mat_f64){gram, 4, 4, 1, 4}));
  CHECK(gram[0] == 4 && gram[3] == -4 && gram[12] == -4 && gram[15] == 4);
  CHECK_OK(datamunge_stats_SVM_confusion_matrix(model, datamunge_mat_f64_of(confusion, 2, 2)));
  CHECK(confusion[0] == 2 && confusion[1] == 0 && confusion[2] == 0 && confusion[3] == 2);

  double votes[8], margins[4];
  size_t predicted[4];
  CHECK_OK(datamunge_stats_SVM_predict(model, features, datamunge_vec_sz_of(predicted, 4),
      (datamunge_mat_f64){votes, 4, 2, 1, 4}, datamunge_mat_f64_of(margins, 4, 1)));
  CHECK(predicted[0] == 0 && predicted[3] == 1);
  CHECK(votes[0] == 1 && votes[4] == 0 && votes[3] == 0 && votes[7] == 1);
  CHECK_NEAR(margins[0], 2.0, 1e-12);
  CHECK_NEAR(margins[3], -2.0, 1e-12);
  double error = -1;
  CHECK_OK(datamunge_stats_SVM_error(labels, datamunge_cvec_sz_of(predicted, 4), &error));
  CHECK(error == 0);
  const size_t unknown[] = {8, 0, SIZE_MAX, 1};
  CHECK_OK(datamunge_stats_SVM_error(datamunge_cvec_sz_of(unknown, 4), datamunge_cvec_sz_of(predicted, 4), &error));
  CHECK(error == 1.0 / 3.0);
  CHECK_STATUS(datamunge_stats_SVM_error((datamunge_cvec_sz){0}, (datamunge_cvec_sz){0}, &error), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_stats_SVMPair pair = {0};
  CHECK_OK(datamunge_stats_SVM_pair(model, 0, &pair));
  CHECK(pair.positive_class == 0 && pair.negative_class == 1 && pair.observations == 4);
  CHECK_NEAR(pair.primal, 0.5, 1e-12);
  CHECK_NEAR(pair.dual, 0.5, 1e-12);
  CHECK_NEAR(pair.gap, 0.0, 1e-12);
  CHECK(pair.sweeps >= options.max_passes);
  datamunge_stats_SVMPairRow row = {0};
  CHECK_OK(datamunge_stats_SVM_pair_row(model, 0, 1, &row));
  CHECK(row.label == 0 && row.row == 1 && row.sign == 1.0);
  CHECK_NEAR(row.alpha, 0.5, 1e-12);
  CHECK_NEAR(row.margin, 1.0, 1e-12);
  CHECK_NEAR(row.slack, 0.0, 1e-12);
  CHECK_STATUS(datamunge_stats_SVM_pair_row(model, 0, 4, &row), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_stats_SVM_free(model);
}

/** @brief Exercises numeric axes and validation, including overflowed kernels. */
static void region_and_errors(void) {
  const double x[] = {-2, -1, -1, 1, 1, -1, 2, 1};
  const size_t y[] = {0, 0, 1, 1};
  const datamunge_cmat_f64 features = datamunge_cmat_f64_of(x, 4, 2);
  const datamunge_cvec_sz labels = datamunge_cvec_sz_of(y, 4);
  datamunge_stats_SVMOptions options = datamunge_stats_SVMOptions_default();
  options.cost = NAN;
  datamunge_stats_SVM* model = NULL;
  CHECK_STATUS(datamunge_stats_SVM_fit(features, labels, 2, &options, &model), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(!model);
  options = datamunge_stats_SVMOptions_default();
  options.scale = 0;
  options.kernel = DATAMUNGE_STATS_SVM_POLYNOMIAL;
  const double large[] = {1e200, 0, -1e200, 0, 0, 0, 0, 0};
  CHECK_STATUS(datamunge_stats_SVM_fit(datamunge_cmat_f64_of(large, 4, 2), labels, 2, &options, &model),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SVM: non-finite kernel value");
  CHECK(!model);
  CHECK_OK(datamunge_stats_SVM_fit(features, labels, 2, NULL, &model));
  if (!model) return;
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (plot) {
    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
    const datamunge_text names[] = {datamunge_text_of("x"), datamunge_text_of("y")};
    const datamunge_text classes[] = {datamunge_text_of("low"), datamunge_text_of("high")};
    CHECK_OK(datamunge_stats_SVM_plot_decision_regions(model, 1, 0, names, classes, 15, NULL, &builder));
    datamunge_plot_PlotView view;
    datamunge_plot_RPlot_view(plot, &view);
    CHECK(view.n_series > 2);
    if (view.n_series > 2) {
      CHECK(view.series[0].kind == DATAMUNGE_PLOT_KIND_POLYGON);
      CHECK(view.series[view.n_series - 1].kind == DATAMUNGE_PLOT_KIND_SCATTER);
    }
    const double invalid[] = {0, 1, -INFINITY, 2};
    CHECK_STATUS(datamunge_stats_SVM_plot_decision_regions(model, 0, 1, names, classes, 15, invalid, &builder),
        DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "SVM::plot_decision_regions: finite limits required");
    datamunge_plot_RPlot_free(plot);
  }
  datamunge_stats_SVM_free(model);
}

/** @brief Checks lexicographic pair order and the class chosen by zero margins. */
static void multiclass_votes(void) {
  const double x[] = {0, 0, 0};
  const size_t y[] = {2, 0, 1};
  const datamunge_cmat_f64 features = datamunge_cmat_f64_of(x, 3, 1);
  datamunge_stats_SVMOptions options = datamunge_stats_SVMOptions_default();
  options.kernel = DATAMUNGE_STATS_SVM_LINEAR;
  datamunge_stats_SVM* model = NULL;
  CHECK_OK(datamunge_stats_SVM_fit(features, datamunge_cvec_sz_of(y, 3), 3, &options, &model));
  if (!model) return;
  const datamunge_stats_SVMTraining fit = datamunge_stats_SVM_training(model);
  CHECK(fit.pair_count == 3 && fit.support_count == 0);
  CHECK(fit.fitted.data[0] == 0 && fit.fitted.data[1] == 0 && fit.fitted.data[2] == 0);
  const size_t expected[][2] = {{0, 1}, {0, 2}, {1, 2}};
  for (size_t i = 0; i < 3; ++i) {
    datamunge_stats_SVMPair pair = {0};
    CHECK_OK(datamunge_stats_SVM_pair(model, i, &pair));
    CHECK(pair.positive_class == expected[i][0] && pair.negative_class == expected[i][1]);
    CHECK(pair.bias == 0.0 && pair.support_count == 0);
  }
  double votes[9] = {0};
  CHECK_OK(datamunge_stats_SVM_predict(model, features, (datamunge_vec_sz){0},
      datamunge_mat_f64_of(votes, 3, 3), (datamunge_mat_f64){0}));
  for (size_t i = 0; i < 3; ++i)
    CHECK(votes[3 * i] == 2.0 && votes[3 * i + 1] == 1.0 && votes[3 * i + 2] == 0.0);
  datamunge_stats_SVM_free(model);
}

int main(void) {
  linear_fit();
  region_and_errors();
  multiclass_votes();
  return check_finish();
}
