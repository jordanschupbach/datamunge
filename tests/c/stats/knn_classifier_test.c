/** @file knn_classifier_test.c
 *  @brief Tests native k-NN voting, scores, plot builders and large-sample risk.
 */
#include <datamunge/stats/knn_classifier.h>

#include "../check.h"

/** @brief Exercises leave-one-out scores, optional shares and tied distances. */
static void test_fit(void) {
  const double x[] = {0, 1, 8, 9};
  const size_t y[] = {0, 0, 1, 1};
  datamunge_stats_KNNClassifier model = {datamunge_cmat_f64_of(x, 4, 1), datamunge_cvec_sz_of(y, 4),
      2, {1, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, false, false}};
  double mean, scale, ss, mult, low, high;
  const datamunge_stats_KNNClassifierScaling fit = {1, &mean, &scale, &ss, &mult, &low, &high};
  size_t fitted[] = {9, 99, 9, 99, 9, 99, 9};
  CHECK_OK(datamunge_stats_KNNClassifier_fit(&model, fit, (datamunge_vec_sz){fitted, 4, 2}));
  CHECK(mean == 0 && scale == 1 && ss == 0 && mult == 1 && low == 0 && high == 9);
  CHECK(fitted[0] == 0 && fitted[2] == 0 && fitted[4] == 1 && fitted[6] == 1);
  CHECK(fitted[1] == 99 && fitted[3] == 99 && fitted[5] == 99);
  const datamunge_stats_KNNClassifierLooScaling loo = {1, &mean, &scale, &ss};
  double path[3] = {-1, -1, -1};
  CHECK_OK(datamunge_stats_KNNClassifier_loo_accuracy_path(&model, loo, 11, datamunge_vec_f64_of(path, 3)));
  CHECK(path[0] == 1 && path[1] == .5 && path[2] == 0);
  CHECK_STATUS(datamunge_stats_KNNClassifier_loo_accuracy_path(&model, loo, 0, datamunge_vec_f64_of(path, 3)),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KNNClassifier::loo_accuracy_path: max_k must be at least 1");

  const size_t compare[] = {0, 1, 1, 1};
  const datamunge_cvec_sz pred = datamunge_cvec_sz_of(compare, 4);
  double cells[4], accuracy;
  CHECK_OK(datamunge_stats_KNNClassifier_training_accuracy(model.classes, pred, &accuracy));
  CHECK(accuracy == .75);
  CHECK_OK(datamunge_stats_KNNClassifier_confusion_matrix(model.classes, pred, datamunge_mat_f64_of(cells, 2, 2)));
  CHECK(cells[0] == 1 && cells[1] == 1 && cells[2] == 0 && cells[3] == 2);

  model.options.k = 2;
  model.options.metric = DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN;
  model.options.weighted = true;
  const double q = 4.5;
  const datamunge_cmat_f64 query = datamunge_cmat_f64_of(&q, 1, 1);
  const datamunge_cvec_f64 inverse = datamunge_cvec_f64_of(&mult, 1);
  double shares[] = {-1, 99, -1}, distance[2];
  size_t prediction = SIZE_MAX, row[2];
  const datamunge_vec_f64 shares_view = {shares, 2, 2};
  CHECK_OK(datamunge_stats_KNNClassifier_predict(&model, inverse, query,
      datamunge_vec_sz_of(&prediction, 1), &shares_view, 1));
  CHECK(prediction == 0 && shares[0] == .5 && shares[2] == .5 && shares[1] == 99);
  const datamunge_stats_KNNNeighborOutput out = {datamunge_vec_sz_of(row, 2), datamunge_vec_f64_of(distance, 2)};
  CHECK_OK(datamunge_stats_KNNClassifier_kneighbors(&model, inverse, query, &out, 1));
  CHECK(row[0] == 1 && row[1] == 2 && distance[0] == 3.5 && distance[1] == 3.5);
}

/** @brief Supplies common plot coordinates for the scatter and native decision surface tests. */
static datamunge_status coordinates(size_t row, void* context, double* x, double* y, bool* present) {
  const double* values = context;
  *x = values[2 * row];
  *y = values[2 * row + 1];
  *present = true;
  return DATAMUNGE_OK;
}

/** @brief Checks per-class series, the misclassification overlay, and decision bounds. */
static void test_plots(void) {
  double x[] = {0, 0, 1, 0, 8, 9, 9, 8};
  const size_t actual[] = {0, 0, 1, 2}, predicted[] = {0, 1, 1, 1};
  const datamunge_text names[] = {{"left", 4}, {"right", 5}};
  const datamunge_stats_KNNClassificationPlot input = {datamunge_cvec_sz_of(actual, 4),
      datamunge_cvec_sz_of(predicted, 4), names, 2, coordinates, x, {"x", 1}, {"y", 1}};
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_KNNClassifier_plot_classification(&builder, &input));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plot, &view);
  CHECK_STR(view.title.data, "KNN Classification");
  CHECK(view.n_series == 3);
  if (view.n_series == 3) {
    CHECK_STR(view.series[2].label.data, "misclassified");
    CHECK(view.series[2].nx == 2 && view.series[2].x[0] == 1 && view.series[2].x[1] == 9);
    CHECK(view.series[2].marker_size == 9);
  }
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  builder = datamunge_plot_RPlot_builder(plot);
  const size_t y[] = {0, 0, 1, 1};
  const double multipliers[] = {1, 1}, limits[] = {-1, 11, -2, 10};
  const datamunge_stats_KNNClassifier model = {datamunge_cmat_f64_of(x, 4, 2), datamunge_cvec_sz_of(y, 4),
      2, {1, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, false, false}};
  const datamunge_stats_KNNDecisionPlot decision = {0, 1, 6, limits, {0}, {0}, names, 2, {"x", 1}, {"y", 1}};
  CHECK_OK(datamunge_stats_KNNClassifier_plot_decision_regions(&builder, &model,
      datamunge_cvec_f64_of(multipliers, 2), &decision));
  datamunge_plot_RPlot_view(plot, &view);
  CHECK_STR(view.title.data, "k-NN decision regions (k = 1)");
  CHECK(view.n_series > 2 && view.settings->x_min == -1 && view.settings->y_min == -2);
  if (view.n_series > 2) {
    CHECK_STR(view.series[view.n_series - 2].label.data, "left");
    CHECK_STR(view.series[view.n_series - 1].label.data, "right");
  }
  datamunge_plot_RPlot_free(plot);
}

/** @brief Checks probability endpoints, fair ties, and parameter validation. */
static void test_risk(void) {
  double risk;
  CHECK_OK(datamunge_stats_knn_asymptotic_risk(0.2, 1, &risk));
  CHECK_NEAR(risk, .32, 1e-15);
  CHECK_OK(datamunge_stats_knn_asymptotic_risk(0.2, 3, &risk));
  CHECK_NEAR(risk, .2624, 1e-15);
  CHECK_OK(datamunge_stats_knn_asymptotic_risk(0.2, 2, &risk));
  CHECK_NEAR(risk, .32, 1e-15);
  CHECK_OK(datamunge_stats_knn_asymptotic_risk(1, SIZE_MAX, &risk));
  CHECK(risk == 0);
  CHECK_STATUS(datamunge_stats_knn_asymptotic_risk(NAN, 2, &risk), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "knn_asymptotic_risk: eta must be in [0, 1]");
}

/** @brief Runs the classifier's native tests. */
int main(void) {
  test_fit();
  test_plots();
  test_risk();
  return check_finish();
}
