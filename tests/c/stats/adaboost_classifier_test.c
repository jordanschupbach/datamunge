#include <datamunge/stats/adaboost_classifier.h>

#include "../check.h"

/** @brief Counts regions and checks a known perfect split. */
typedef struct Regions {
  size_t count; /**< Visited rectangle count. */
  int stop;     /**< Stop on the first rectangle when nonzero. */
} Regions;

/** @brief Checks the vertical rectangles from the example split at zero. */
static datamunge_status count_region(void* user, double x_min, double x_max, double y_min, double y_max, int label) {
  Regions* state = user;
  CHECK(y_min < -2 && y_max > 2);
  if (state->count == 0) {
    CHECK(x_min < -2 && x_max == 0);
    CHECK(label == -1);
  } else {
    CHECK(x_min == 0 && x_max > 2);
    CHECK(label == 1);
  }
  ++state->count;
  return state->stop ? DATAMUNGE_RUNTIME_ERROR : DATAMUNGE_OK;
}

/** @brief Covers strided models and outputs, training diagnostics and region callbacks. */
static void perfect_split(void) {
  const double x[] = {-2, -1, 1, 2, 2, -2, 2, -2};
  const int32_t y[] = {1, 0, 1, 0, -1, 0, -1};
  const datamunge_cmat_f64 features = {x, 4, 2, 1, 4};
  const datamunge_cvec_i32 labels = {y + 6, 4, -2};
  datamunge_stats_AdaBoostClassifier* model = NULL;
  CHECK_OK(datamunge_stats_AdaBoostClassifier_fit(features, labels, 8, &model));
  if (!model) return;

  const datamunge_stats_AdaBoostEnsembleView fitted = datamunge_stats_AdaBoostClassifier_ensemble(model);
  CHECK(fitted.rounds == 1);
  if (fitted.rounds != 1) {
    datamunge_stats_AdaBoostClassifier_free(model);
    return;
  }
  CHECK(fitted.stumps[0].feature == 0);
  CHECK(fitted.stumps[0].threshold == 0);
  CHECK(fitted.weak_error[0] == 0 && fitted.training_error[0] == 0);
  datamunge_stats_AdaBoostRound round = {0};
  CHECK_OK(datamunge_stats_AdaBoostClassifier_history(model, &round, 1));
  CHECK(round.normalization == 0 && round.bound == 0);
  CHECK(round.training_error == 0 && round.stump.alpha > 0);
  CHECK_STATUS(datamunge_stats_AdaBoostClassifier_history(model, &round, 0), DATAMUNGE_INVALID_ARGUMENT);

  double scores[] = {99, 99, 99, 99, 99, 99, 99};
  CHECK_OK(datamunge_stats_AdaBoostClassifier_scores(model, features, 50, (datamunge_vec_f64){scores, 4, 2}));
  CHECK(scores[0] == -round.stump.alpha && scores[6] == round.stump.alpha && scores[1] == 99);
  int32_t votes[4];
  CHECK_OK(datamunge_stats_AdaBoostClassifier_predict(model, features, datamunge_vec_i32_of(votes, 4)));
  CHECK(votes[0] == -1 && votes[1] == -1 && votes[2] == 1 && votes[3] == 1);
  CHECK_OK(datamunge_stats_AdaBoostClassifier_round_predictions(model, features, 0, datamunge_vec_i32_of(votes, 4)));
  CHECK(votes[0] == -1 && votes[1] == -1 && votes[2] == 1 && votes[3] == 1);
  CHECK_STATUS(datamunge_stats_AdaBoostClassifier_round_predictions(model, features, 1, datamunge_vec_i32_of(votes, 4)),
               DATAMUNGE_OUT_OF_RANGE);

  double error = -1, staged = -1, margins[4], importance[2];
  CHECK_OK(datamunge_stats_AdaBoostClassifier_error(model, features, labels, 0, &error));
  CHECK(error == 0);
  CHECK_OK(datamunge_stats_AdaBoostClassifier_staged_error(model, features, labels, datamunge_vec_f64_of(&staged, 1)));
  CHECK(staged == 0);
  CHECK_OK(datamunge_stats_AdaBoostClassifier_margins(model, features, labels, 0, datamunge_vec_f64_of(margins, 4)));
  for (size_t i = 0; i < 4; ++i) CHECK(margins[i] == 1);
  CHECK_OK(datamunge_stats_AdaBoostClassifier_importance(model, datamunge_vec_f64_of(importance, 2)));
  CHECK(importance[0] == 1 && importance[1] == 0);

  double limits[4];
  CHECK_OK(datamunge_stats_AdaBoostClassifier_region_limits(model, limits));
  CHECK_NEAR(limits[0], -2.2, 1e-14);
  CHECK_NEAR(limits[3], 2.2, 1e-14);
  Regions regions = {0, 0};
  CHECK_OK(datamunge_stats_AdaBoostClassifier_regions(model, count_region, &regions));
  CHECK(regions.count == 2);
  regions = (Regions){0, 1};
  CHECK_STATUS(datamunge_stats_AdaBoostClassifier_regions(model, count_region, &regions), DATAMUNGE_RUNTIME_ERROR);
  CHECK(regions.count == 1);

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (plot) {
    const datamunge_text names[] = {datamunge_text_of("x"), datamunge_text_of("y")};
    const datamunge_text classes[] = {datamunge_text_of("negative"), datamunge_text_of("positive")};
    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
    CHECK_OK(datamunge_stats_AdaBoostClassifier_plot_regions(model, names, &builder));
    CHECK_OK(datamunge_stats_AdaBoostClassifier_plot_points(features, labels, classes, &builder));
    datamunge_plot_PlotView view;
    datamunge_plot_RPlot_view(plot, &view);
    CHECK(view.n_series == 4);
    CHECK(!view.settings->show_grid);
    if (view.n_series == 4) {
      CHECK(view.series[0].kind == DATAMUNGE_PLOT_KIND_POLYGON);
      CHECK(view.series[1].kind == DATAMUNGE_PLOT_KIND_POLYGON);
      CHECK(view.series[2].kind == DATAMUNGE_PLOT_KIND_SCATTER && view.series[2].nx == 2);
      CHECK(view.series[3].kind == DATAMUNGE_PLOT_KIND_SCATTER && view.series[3].nx == 2);
    }
    datamunge_plot_RPlot_free(plot);
  }

  const datamunge_cmat_f64 empty = datamunge_cmat_f64_of(NULL, 0, 2);
  const datamunge_cvec_i32 no_labels = datamunge_cvec_i32_of(NULL, 0);
  CHECK_OK(datamunge_stats_AdaBoostClassifier_error(model, empty, no_labels, 0, &error));
  CHECK(error == 0);
  CHECK_OK(datamunge_stats_AdaBoostClassifier_staged_error(model, empty, no_labels, datamunge_vec_f64_of(&staged, 1)));
  CHECK(staged == 0);
  CHECK_OK(datamunge_stats_AdaBoostClassifier_scores(model, empty, 0, datamunge_vec_f64_of(NULL, 0)));
  CHECK_STATUS(datamunge_stats_AdaBoostClassifier_scores(model, empty, 0, datamunge_vec_f64_of(scores, 1)),
               DATAMUNGE_INVALID_ARGUMENT);
  datamunge_stats_AdaBoostClassifier_free(model);
}

/** @brief Covers a chance-only model and training validation. */
static void no_improvement(void) {
  const double values[] = {0, 0, 0, 0};
  const int32_t y[] = {-1, 1, -1, 1};
  const datamunge_cmat_f64 x = datamunge_cmat_f64_of(values, 4, 1);
  const datamunge_cvec_i32 labels = datamunge_cvec_i32_of(y, 4);
  datamunge_stats_AdaBoostClassifier* model = NULL;
  CHECK_STATUS(datamunge_stats_AdaBoostClassifier_fit(x, labels, 0, &model), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "AdaBoostClassifier: n_rounds must be at least 1");
  CHECK(!model);
  CHECK_STATUS(datamunge_stats_AdaBoostClassifier_fit(x, datamunge_cvec_i32_of(y, 3), 8, &model),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_AdaBoostClassifier_fit(x, (datamunge_cvec_i32){y, 4, 0}, 8, &model),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK(!model);
  const int32_t bad[] = {-1, 2, -1, 1};
  CHECK_STATUS(datamunge_stats_AdaBoostClassifier_fit(x, datamunge_cvec_i32_of(bad, 4), 8, &model),
               DATAMUNGE_INVALID_ARGUMENT);
  const double nan_predictor[] = {0, NAN, 2, 4};
  CHECK_STATUS(datamunge_stats_AdaBoostClassifier_fit(datamunge_cmat_f64_of(nan_predictor, 4, 1), labels, 8, &model),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "adaboost: predictors must not contain NaN");
  CHECK(!model);
  CHECK_OK(datamunge_stats_AdaBoostClassifier_fit(x, labels, 8, &model));
  if (!model) return;
  CHECK(datamunge_stats_AdaBoostClassifier_ensemble(model).rounds == 0);
  double error = -1, margins[4], limits[4];
  int32_t guesses[4];
  CHECK_OK(datamunge_stats_AdaBoostClassifier_predict(model, x, datamunge_vec_i32_of(guesses, 4)));
  for (size_t i = 0; i < 4; ++i) CHECK(guesses[i] == 1);
  CHECK_OK(datamunge_stats_AdaBoostClassifier_error(model, x, labels, 42, &error));
  CHECK(error == 0.5);
  CHECK_OK(datamunge_stats_AdaBoostClassifier_margins(model, x, labels, 42, datamunge_vec_f64_of(margins, 4)));
  for (size_t i = 0; i < 4; ++i) CHECK(margins[i] == 0);
  CHECK_STATUS(datamunge_stats_AdaBoostClassifier_region_limits(model, limits), DATAMUNGE_LOGIC_ERROR);
  datamunge_stats_AdaBoostClassifier_free(model);
  datamunge_stats_AdaBoostClassifier_free(NULL);
}

int main(void) {
  CHECK_OK(datamunge_stats_AdaBoostClassifier_check_rounds(8));
  perfect_split();
  no_improvement();
  return check_finish();
}
