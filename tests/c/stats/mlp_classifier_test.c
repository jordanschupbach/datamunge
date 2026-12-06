#include <datamunge/stats/mlp_classifier.h>

#include "../check.h"

/** @brief Tracks the compatibility stream's layer and epoch calls. */
typedef struct Draws {
  size_t initializations; /**< Number of visits to initializer. */
  size_t permutations;   /**< Number of epoch shuffles. */
  int fail;              /**< Force a shuffle failure when nonzero. */
} Draws;

/** @brief Deterministic weights for checking the callback contract. */
static datamunge_status initialize(void* user, double sd, double* weights, size_t count) {
  Draws* draws = user;
  ++draws->initializations;
  CHECK(sd > 0.0);
  for (size_t i = 0; i < count; ++i) weights[i] = (i % 2 ? -0.25 : 0.25) * sd;
  return DATAMUNGE_OK;
}

/** @brief Reverses the current order, or propagates a requested failure. */
static datamunge_status shuffle(void* user, size_t* rows, size_t count) {
  Draws* draws = user;
  ++draws->permutations;
  CHECK(count == 4);
  if (draws->fail) return DATAMUNGE_RUNTIME_ERROR;
  for (size_t i = 0; i < count / 2; ++i) {
    const size_t first = rows[i];
    rows[i] = rows[count - 1 - i];
    rows[count - 1 - i] = first;
  }
  return DATAMUNGE_OK;
}

/** @brief Exercises training, views, inference and native graphics. */
static void fit_and_plot(void) {
  const double x[] = {-2, -1, 1, 2, 1, -1, 1, -1};
  const size_t y[] = {1, 1, 0, 0};
  const datamunge_cmat_f64 features = {x, 4, 2, 1, 4};
  const datamunge_cvec_sz truth = {y + 3, 4, -1};
  datamunge_stats_MLPClassifierOptions options = datamunge_stats_MLPClassifierOptions_default();
  CHECK(options.max_epochs == 400 && options.hidden.size == 1);
  options.hidden = datamunge_cvec_sz_of(NULL, 0);
  options.max_epochs = 100;
  options.batch_size = 0;
  options.learning_rate = 0.15;
  datamunge_stats_MLPClassifier* model = NULL;
  CHECK_OK(datamunge_stats_MLPClassifier_fit(features, truth, 2, &options, NULL, &model));
  if (!model) return;
  const datamunge_stats_MLPTraining fit = datamunge_stats_MLPClassifier_training(model);
  CHECK(fit.architecture.size == 2 && fit.architecture.data[0] == 2 && fit.architecture.data[1] == 2);
  CHECK(fit.parameters == 6 && fit.fitted.size == 4);
  CHECK(fit.loss.size == 100);
  CHECK(fit.loss.data[99] < fit.loss.data[0]);
  CHECK(fit.correct == 4 && datamunge_stats_MLPClassifier_training_accuracy(model) == 1.0);
  CHECK(fit.confusion.data[0] == 2 && fit.confusion.data[3] == 2);
  CHECK(fit.confusion.data[1] == 0 && fit.confusion.data[2] == 0);

  double probabilities[8];
  size_t predicted[4];
  CHECK_OK(datamunge_stats_MLPClassifier_predict(model, features, (datamunge_mat_f64){probabilities, 4, 2, 1, 4},
      datamunge_vec_sz_of(predicted, 4)));
  for (size_t i = 0; i < 4; ++i) {
    CHECK_NEAR(probabilities[i] + probabilities[4 + i], 1.0, 1e-15);
    CHECK(predicted[i] == datamunge_cvec_sz_get(truth, i));
  }
  double accuracy = -1.0;
  const size_t unseen[] = {9, 0, 1, 1};
  CHECK_OK(datamunge_stats_MLPClassifier_accuracy(model, features, datamunge_cvec_sz_of(unseen, 4), &accuracy));
  CHECK(accuracy == 0.75);
  CHECK_STATUS(datamunge_stats_MLPClassifier_predict(model, features, (datamunge_mat_f64){0},
      datamunge_vec_sz_of(predicted, 3)), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (plot) {
    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
    const datamunge_text labels[] = {datamunge_text_of("low"), datamunge_text_of("high")};
    CHECK_OK(datamunge_stats_MLPClassifier_plot_regions(model, 0, 1, 12, datamunge_text_of("x"),
        datamunge_text_of("y"), labels, &builder));
    CHECK_OK(datamunge_stats_MLPClassifier_plot_loss(model, &builder));
    datamunge_plot_PlotView state;
    datamunge_plot_RPlot_view(plot, &state);
    CHECK(state.n_series == 3);
    if (state.n_series == 3) {
      CHECK(state.series[0].nx + state.series[1].nx == 144);
      CHECK(state.series[2].nx == 100);
    }
    datamunge_plot_RPlot_free(plot);
  }
  datamunge_stats_MLPClassifier_free(model);
}

/** @brief Checks option errors, zero-width layers, and callback failure propagation. */
static void control_cases(void) {
  const double x[] = {-2, -1, 1, 2};
  const size_t y[] = {0, 0, 1, 1}, hidden[] = {2, 0};
  const datamunge_cmat_f64 features = datamunge_cmat_f64_of(x, 4, 1);
  const datamunge_cvec_sz truth = datamunge_cvec_sz_of(y, 4);
  datamunge_stats_MLPClassifierOptions options = datamunge_stats_MLPClassifierOptions_default();
  datamunge_stats_MLPClassifier* model = NULL;
  options.max_epochs = 0;
  CHECK_STATUS(datamunge_stats_MLPClassifier_fit(features, truth, 2, &options, NULL, &model),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MLPClassifier: max_epochs must be at least 1");
  CHECK(!model);
  options.hidden = datamunge_cvec_sz_of(hidden, 2);
  options.max_epochs = 2;
  options.activation = DATAMUNGE_STATS_MLP_SIGMOID;
  Draws draws = {0, 0, 1};
  const datamunge_stats_MLPRandom random = {&draws, initialize, shuffle};
  CHECK_STATUS(datamunge_stats_MLPClassifier_fit(features, truth, 2, &options, &random, &model),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK(!model && draws.initializations == 3 && draws.permutations == 1);
  draws = (Draws){0};
  CHECK_OK(datamunge_stats_MLPClassifier_fit(features, truth, 2, &options, &random, &model));
  if (!model) return;
  const datamunge_stats_MLPTraining fit = datamunge_stats_MLPClassifier_training(model);
  CHECK(draws.initializations == 3 && draws.permutations == 2);
  CHECK(fit.parameters == 6 && fit.converged);
  CHECK_NEAR(fit.loss.data[1], log(2.0), 1e-15);
  datamunge_stats_MLPClassifier_free(model);
}

int main(void) {
  fit_and_plot();
  control_cases();
  return check_finish();
}
