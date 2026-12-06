/** @file gbm_regressor.c
 *  @brief Squared-error gradient boosting over the native decision tree.
 */
#include <datamunge/stats/gbm_regressor.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdlib.h>

/** @brief Short name for the ensemble. */
typedef datamunge_stats_GBMRegressor Model;
/** @brief Short name for the ensemble fitting controls. */
typedef datamunge_stats_GBMRegressorOptions Options;
/** @brief Short name for a native weak learner. */
typedef datamunge_stats_DecisionTreeRegressor Tree;

/** @brief Owns the immutable ensemble and its training results. */
struct datamunge_stats_GBMRegressor {
  Tree** trees;             /**< Trees in boosting order. */
  size_t count;             /**< Number of successfully fitted trees. */
  size_t n;                 /**< Training rows. */
  size_t p;                 /**< Expanded predictor count. */
  double initial;           /**< Initial prediction for every row. */
  double learning_rate;     /**< Multiplier on the predictions of each tree. */
  double* training;         /**< Responses, fitted values and then MSE by round. */
};

/** @brief Records an allocation failure. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "GBMRegressor: out of memory");
}

/** @brief Reports dimensions that cannot be represented by the workspace. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "GBMRegressor: dimensions are too large");
}

datamunge_stats_GBMRegressorOptions datamunge_stats_GBMRegressorOptions_default(void) {
  return (Options){.n_trees = 100, .learning_rate = 0.1, .max_depth = 3, .min_samples_split = 2,
                   .min_samples_leaf = 1, .subsample = 1.0, .seed = 42};
}

datamunge_status datamunge_stats_GBMRegressorOptions_check(const datamunge_stats_GBMRegressorOptions* options) {
  if (!options) return DATAMUNGE_OK;
  if (!options->n_trees)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GBMRegressor: n_trees must be at least 1");
  if (options->subsample <= 0.0 || options->subsample > 1.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GBMRegressor: subsample must be in (0, 1]");
  return DATAMUNGE_OK;
}

/** @brief Compares sample row indices in their original training order. */
static int compare_rows(const void* a, const void* b) {
  const size_t l = *(const size_t*)a, r = *(const size_t*)b;
  return (l > r) - (l < r);
}

/** @brief Draws a sorted sample without replacement using a partial Fisher–Yates shuffle. */
static void sample_rows(size_t* rows, size_t n, size_t size, datamunge_random_SplitMix64* rng) {
  for (size_t i = 0; i < n; ++i) rows[i] = i;
  for (size_t i = 0; i < size; ++i) {
    const size_t j = i + (size_t)(datamunge_random_SplitMix64_next(rng) % (n - i));
    const size_t swap = rows[i];
    rows[i] = rows[j];
    rows[j] = swap;
  }
  qsort(rows, size, sizeof *rows, compare_rows);
}

/** @brief Adds one tree's scaled predictions to the supplied scores in observation order. */
static datamunge_status update_scores(const Tree* tree, datamunge_cmat_f64 x, double rate, double* scores,
    double* contribution) {
  DATAMUNGE_TRY(datamunge_stats_DecisionTreeRegressor_predict(tree, x,
      datamunge_vec_f64_of(contribution, x.rows), (datamunge_vec_sz){0}));
  for (size_t i = 0; i < x.rows; ++i) scores[i] += rate * contribution[i];
  return DATAMUNGE_OK;
}

/** @brief Fits all weak learners and records their full-training MSE. */
static datamunge_status fit_trees(Model* model, datamunge_cmat_f64 x, Options options) {
  const size_t n = x.rows, p = x.cols;
  const int subsample = options.subsample < 1.0;
  const double rounded = subsample ? round(options.subsample * (double)n) : (double)n;
  const size_t size = rounded < 1.0 ? 1 : rounded >= (double)n ? n : (size_t)rounded;
  if (size > SIZE_MAX / sizeof(double) / p) return too_large();
  double* scores = model->training + n;
  double* deviance = scores + n;
  double* residual = datamunge_calloc(size, sizeof *residual);
  double* contribution = datamunge_calloc(n, sizeof *contribution);
  double* sample = subsample ? datamunge_alloc(size * p * sizeof *sample) : NULL;
  size_t* rows = subsample ? datamunge_calloc(n, sizeof *rows) : NULL;
  datamunge_status status = DATAMUNGE_OK;
  if (!residual || !contribution || (subsample && (!sample || !rows))) {
    status = no_memory();
    goto done;
  }
  const datamunge_cmat_f64 learner_x = subsample ? datamunge_cmat_f64_of(sample, size, p) : x;
  const datamunge_cvec_f64 learner_y = datamunge_cvec_f64_of(residual, size);
  datamunge_random_SplitMix64 rng;
  datamunge_random_SplitMix64_seed(&rng, options.seed);
  datamunge_stats_DecisionTreeRegressorOptions tree = datamunge_stats_DecisionTreeRegressorOptions_default();
  tree.max_depth = options.max_depth;
  tree.min_samples_split = options.min_samples_split;
  tree.min_samples_leaf = options.min_samples_leaf;
  for (size_t t = 0; t < options.n_trees; ++t) {
    if (subsample) {
      sample_rows(rows, n, size, &rng);
      for (size_t i = 0; i < size; ++i) {
        const size_t r = rows[i];
        residual[i] = model->training[r] - scores[r];
        for (size_t j = 0; j < p; ++j) sample[i * p + j] = datamunge_cmat_f64_get(x, r, j);
      }
    } else {
      for (size_t i = 0; i < n; ++i) residual[i] = model->training[i] - scores[i];
    }
    status = datamunge_stats_DecisionTreeRegressor_create(learner_x, learner_y, &tree, &model->trees[t]);
    if (status != DATAMUNGE_OK) break;
    ++model->count;
    status = update_scores(model->trees[t], x, options.learning_rate, scores, contribution);
    if (status != DATAMUNGE_OK) break;
    double sse = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const double delta = model->training[i] - scores[i];
      sse += delta * delta;
    }
    deviance[t] = sse / (double)n;
  }
done:
  datamunge_free(rows);
  datamunge_free(sample);
  datamunge_free(contribution);
  datamunge_free(residual);
  return status;
}

datamunge_status datamunge_stats_GBMRegressor_create(datamunge_cmat_f64 x, datamunge_cvec_f64 y,
    const datamunge_stats_GBMRegressorOptions* options, datamunge_stats_GBMRegressor** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GBMRegressor: missing output");
  *out = NULL;
  DATAMUNGE_TRY(datamunge_stats_GBMRegressorOptions_check(options));
  if (!x.rows || x.rows != y.size || !y.data || (x.cols && !x.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GBMRegressor: incompatible training views");
  if (!x.cols) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Formula: unknown column: x0");
  const Options opts = options ? *options : datamunge_stats_GBMRegressorOptions_default();
  if (!opts.max_depth)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeRegressor: max_depth must be at least 1");
  if (opts.n_trees > SIZE_MAX / sizeof(double) || opts.n_trees > SIZE_MAX / sizeof(Tree*) ||
      x.rows > (SIZE_MAX / sizeof(double) - opts.n_trees) / 2 || x.cols > SIZE_MAX / sizeof(double))
    return too_large();

  Model* model = datamunge_calloc(1, sizeof *model);
  if (!model) return no_memory();
  model->trees = datamunge_calloc(opts.n_trees, sizeof *model->trees);
  model->training = datamunge_alloc((2 * x.rows + opts.n_trees) * sizeof *model->training);
  if (!model->trees || !model->training) {
    datamunge_stats_GBMRegressor_free(model);
    return no_memory();
  }
  model->n = x.rows;
  model->p = x.cols;
  model->learning_rate = opts.learning_rate;
  double sum = 0.0;
  for (size_t i = 0; i < x.rows; ++i) {
    model->training[i] = datamunge_cvec_f64_get(y, i);
    sum += model->training[i];
  }
  model->initial = sum / (double)x.rows;
  for (size_t i = 0; i < x.rows; ++i) model->training[x.rows + i] = model->initial;

  const datamunge_status status = fit_trees(model, x, opts);
  if (status == DATAMUNGE_OK) *out = model;
  else datamunge_stats_GBMRegressor_free(model);
  return status;
}

void datamunge_stats_GBMRegressor_free(datamunge_stats_GBMRegressor* model) {
  if (!model) return;
  for (size_t i = 0; i < model->count; ++i) datamunge_stats_DecisionTreeRegressor_free(model->trees[i]);
  datamunge_free(model->trees);
  datamunge_free(model->training);
  datamunge_free(model);
}

datamunge_stats_GBMRegressorView datamunge_stats_GBMRegressor_view(const datamunge_stats_GBMRegressor* model) {
  if (!model) return (datamunge_stats_GBMRegressorView){0};
  const double* fitted = model->training + model->n;
  return (datamunge_stats_GBMRegressorView){
      model->p, model->initial, datamunge_cvec_f64_of(fitted, model->n),
      datamunge_cvec_f64_of(fitted + model->n, model->count)};
}

const datamunge_stats_DecisionTreeRegressor* datamunge_stats_GBMRegressor_tree(
    const datamunge_stats_GBMRegressor* model, size_t round) {
  return model && round < model->count ? model->trees[round] : NULL;
}

datamunge_status datamunge_stats_GBMRegressor_staged_predict(const datamunge_stats_GBMRegressor* model,
    datamunge_cmat_f64 x, datamunge_cvec_sz rounds, datamunge_mat_f64 out) {
  if (!model || x.cols != model->p || (x.rows && !x.data) || (rounds.size && !rounds.data) ||
      out.rows != rounds.size || out.cols != x.rows || (out.rows && out.cols && !out.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GBMRegressor::staged_predict: incompatible views");
  size_t limit = 0;
  for (size_t i = 0; i < rounds.size; ++i) {
    const size_t r = datamunge_cvec_sz_get(rounds, i);
    if (r > model->count)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GBMRegressor::staged_predict: round count above n_trees()");
    if (r > limit) limit = r;
  }
  if (!rounds.size || !x.rows) return DATAMUNGE_OK;
  if (x.rows > SIZE_MAX / sizeof(double) / 2) return too_large();

  double* scores = datamunge_alloc(2 * x.rows * sizeof *scores);
  if (!scores) return no_memory();
  double* contribution = scores + x.rows;
  for (size_t i = 0; i < x.rows; ++i) scores[i] = model->initial;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t done = 0; ; ++done) {
    for (size_t s = 0; s < rounds.size; ++s)
      if (datamunge_cvec_sz_get(rounds, s) == done)
        for (size_t i = 0; i < x.rows; ++i) *datamunge_mat_f64_at(out, s, i) = scores[i];
    if (done == limit) break;
    status = update_scores(model->trees[done], x, model->learning_rate, scores, contribution);
    if (status != DATAMUNGE_OK) break;
  }
  datamunge_free(scores);
  return status;
}

datamunge_status datamunge_stats_GBMRegressor_predict(const datamunge_stats_GBMRegressor* model,
    datamunge_cmat_f64 x, datamunge_vec_f64 out) {
  if (!model) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GBMRegressor::predict: missing fit");
  return datamunge_stats_GBMRegressor_staged_predict(model, x, datamunge_cvec_sz_of(&model->count, 1),
      (datamunge_mat_f64){out.data, 1, out.size, 0, out.stride});
}

datamunge_status datamunge_stats_GBMRegressor_feature_importance(const datamunge_stats_GBMRegressor* model,
    datamunge_vec_f64 out) {
  if (!model || !out.data || out.size != model->p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GBMRegressor::feature_importance: incompatible output");
  double* sums = datamunge_calloc(2 * model->p, sizeof *sums);
  if (!sums) return no_memory();
  double* single = sums + model->p;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t t = 0; t < model->count; ++t) {
    status = datamunge_stats_DecisionTreeRegressor_feature_importance(model->trees[t],
        datamunge_vec_f64_of(single, model->p));
    if (status != DATAMUNGE_OK) break;
    for (size_t j = 0; j < model->p; ++j) sums[j] += single[j];
  }
  if (status == DATAMUNGE_OK)
    for (size_t j = 0; j < model->p; ++j) *datamunge_vec_f64_at(out, j) = sums[j] / (double)model->count;
  datamunge_free(sums);
  return status;
}

datamunge_stats_GBMRegressorDiagnostics datamunge_stats_GBMRegressor_diagnostics(
    const datamunge_stats_GBMRegressor* model) {
  if (!model) return (datamunge_stats_GBMRegressorDiagnostics){1.0, copysign(NAN, -1.0)};
  const double* y = model->training;
  const double* fitted = y + model->n;
  double sum = 0.0, tss = 0.0, rss = 0.0;
  for (size_t i = 0; i < model->n; ++i) sum += y[i];
  const double mean = sum / (double)model->n;
  for (size_t i = 0; i < model->n; ++i) {
    const double dt = y[i] - mean, dr = y[i] - fitted[i];
    tss += dt * dt;
    rss += dr * dr;
  }
  return (datamunge_stats_GBMRegressorDiagnostics){tss > 0.0 ? 1.0 - rss / tss : 1.0, sqrt(rss / (double)model->n)};
}

datamunge_status datamunge_stats_GBMRegressor_plot_training_deviance(const datamunge_stats_GBMRegressor* model,
    datamunge_plot_PlotBuilder* plot) {
  if (!plot || !plot->vt || !plot->vt->add_series || !plot->vt->set_text)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GBMRegressor::plot_training_deviance: missing plot builder");
  const datamunge_cvec_f64 mse = datamunge_stats_GBMRegressor_view(model).training_deviance;
  double* axis = mse.size ? datamunge_alloc(mse.size * sizeof *axis) : NULL;
  if (mse.size && !axis) return no_memory();
  for (size_t i = 0; i < mse.size; ++i) axis[i] = (double)(i + 1);
  const datamunge_plot_RGB red = {220, 38, 38, 1.0};
  const datamunge_status status = datamunge_plot_line(plot, axis, mse.size, mse.data, mse.size,
      datamunge_text_of("training MSE"), red, 2.0);
  datamunge_free(axis);
  DATAMUNGE_TRY(status);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Training Deviance")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Boosting iteration")));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Mean squared error"));
}
