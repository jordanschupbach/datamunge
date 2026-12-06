/** @file knn_classifier.c
 *  @brief Native k-NN voting, leave-one-out diagnostics and classification figures.
 */
#include <datamunge/stats/knn_classifier.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/class_regions.h>
#include <datamunge/plot/palette.h>

#include "detail/knn_search.h"

#include <math.h>
#include <string.h>

/** @brief Scratch storage reused across one batch of votes. */
typedef struct VoteSearch {
  datamunge_stats_KnnSearch search; /**< Owns the ranking workspace. */
  double* votes;                   /**< One vote total per class. */
} VoteSearch;

/** @brief Reports an allocation failure in the classifier. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "KNNClassifier: out of memory");
}

/** @brief Validates dimensions, class codes and the neighbour count. */
static datamunge_status check_model(const datamunge_stats_KNNClassifier* model) {
  if (!model) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNClassifier: missing model");
  if (!model->options.k) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNClassifier: k must be at least 1");
  if (model->class_count < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNClassifier: response must have at least 2 distinct classes, found %zu",
        model->class_count);
  const datamunge_cmat_f64 x = model->predictors;
  if (!x.rows || (x.cols && !x.data) || model->classes.size != x.rows || !model->classes.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNClassifier: nonempty aligned predictors and classes required");
  size_t first = datamunge_cvec_sz_get(model->classes, 0);
  bool multiple = false;
  for (size_t i = 0; i < x.rows; ++i) {
    const size_t id = datamunge_cvec_sz_get(model->classes, i);
    if (id >= model->class_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNClassifier: invalid class ID");
    multiple |= id != first;
  }
  if (!multiple)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNClassifier: response must have at least 2 distinct classes, found 1");
  return DATAMUNGE_OK;
}

/** @brief Checks the shape and scaling of a matrix to be classified. */
static datamunge_status check_query(const datamunge_stats_KNNClassifier* model, datamunge_cvec_f64 multipliers,
    datamunge_cmat_f64 query) {
  DATAMUNGE_TRY(check_model(model));
  const size_t p = model->predictors.cols;
  if (multipliers.size != p || query.cols != p || (p && (!multipliers.data || (query.rows && !query.data))))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNClassifier: query and scaling must match the training features");
  return DATAMUNGE_OK;
}

/** @brief Allocates one ranking workspace and one vote vector. */
static datamunge_status init_votes(const datamunge_stats_KNNClassifier* model, VoteSearch* work) {
  DATAMUNGE_TRY(datamunge_stats_knn_search_init(model->predictors.rows, &work->search));
  work->votes = datamunge_calloc(model->class_count, sizeof(*work->votes));
  if (!work->votes) {
    datamunge_stats_knn_search_clear(&work->search);
    return no_memory();
  }
  return DATAMUNGE_OK;
}

/** @brief Releases both parts of a prediction workspace. */
static void clear_votes(VoteSearch* work) {
  datamunge_stats_knn_search_clear(&work->search);
  datamunge_free(work->votes);
}

/** @brief Returns the lowest ID whose vote matches the maximum. */
static size_t winning_class(const double* votes, size_t count) {
  size_t best = 0;
  for (size_t i = 1; i < count; ++i)
    if (votes[best] < votes[i]) best = i;
  return best;
}

/** @brief Adds the vote from neighbour position i, using its observed class. */
static void add_vote(const datamunge_stats_KNNClassifier* model, datamunge_stats_KnnRanked ranked,
    size_t i, double* votes) {
  const size_t row = ranked.rows[i];
  const size_t id = datamunge_cvec_sz_get(model->classes, row);
  votes[id] += datamunge_stats_detail_knn_weight(ranked.distance[row], model->options.weighted);
}

/** @brief Predicts a row and keeps its normalized vote shares in the workspace. */
static size_t classify(const datamunge_stats_KNNClassifier* model, VoteSearch* work,
    datamunge_cvec_f64 query, datamunge_cvec_f64 multipliers, size_t excluded) {
  const size_t count = model->class_count;
  const datamunge_stats_KnnRanked ranked = datamunge_stats_knn_search(&work->search, model->predictors,
      query, model->options.metric, model->options.k, multipliers, excluded);
  memset(work->votes, 0, count * sizeof(*work->votes));
  for (size_t i = 0; i < ranked.count; ++i) add_vote(model, ranked, i, work->votes);
  double total = 0;
  for (size_t i = 0; i < count; ++i) total += work->votes[i];
  if (total > 0)
    for (size_t i = 0; i < count; ++i) work->votes[i] /= total;
  return winning_class(work->votes, count);
}

/** @brief Writes extrema in feature order, ignoring NaN coordinates as in the C++ fit. */
static void feature_ranges(datamunge_cmat_f64 x, double* minimum, double* maximum) {
  for (size_t j = 0; j < x.cols; ++j) {
    minimum[j] = INFINITY;
    maximum[j] = -INFINITY;
  }
  for (size_t i = 0; i < x.rows; ++i)
    for (size_t j = 0; j < x.cols; ++j) {
      const double value = datamunge_cmat_f64_get(x, i, j);
      if (value < minimum[j]) minimum[j] = value;
      if (maximum[j] < value) maximum[j] = value;
    }
}

datamunge_status datamunge_stats_KNNClassifier_fit(const datamunge_stats_KNNClassifier* model,
    datamunge_stats_KNNClassifierScaling scaling, datamunge_vec_sz fitted) {
  DATAMUNGE_TRY(check_model(model));
  const datamunge_cmat_f64 X = model->predictors;
  const size_t p = X.cols, n = X.rows;
  if (scaling.size < p || (p && (!scaling.mean || !scaling.scale || !scaling.ss || !scaling.multipliers ||
      !scaling.minimum || !scaling.maximum)) || fitted.size < n || !fitted.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNClassifier: insufficient fitted output buffers");

  double* mult = datamunge_calloc(p, sizeof(*mult));
  if (!mult) return no_memory();
  VoteSearch work;
  const datamunge_status status = init_votes(model, &work);
  if (status == DATAMUNGE_OK) {
    feature_ranges(X, scaling.minimum, scaling.maximum);
    datamunge_stats_detail_knn_scaling(X, model->options.standardize, scaling.mean, scaling.scale, scaling.ss);
    datamunge_stats_detail_knn_multipliers(scaling.scale, p, scaling.multipliers);
    for (size_t i = 0; i < n; ++i) {
      datamunge_stats_detail_knn_loo_multipliers(scaling.mean, scaling.scale, scaling.ss,
          X, i, model->options.standardize, mult);
      *datamunge_vec_sz_at(fitted, i) = classify(model, &work, datamunge_stats_knn_row_view(X, i),
          datamunge_cvec_f64_of(mult, p), i);
    }
    clear_votes(&work);
  }
  datamunge_free(mult);
  return status;
}

datamunge_status datamunge_stats_KNNClassifier_predict(const datamunge_stats_KNNClassifier* model,
    datamunge_cvec_f64 multipliers, datamunge_cmat_f64 query, datamunge_vec_sz classes,
    const datamunge_vec_f64* shares, size_t share_count) {
  DATAMUNGE_TRY(check_query(model, multipliers, query));
  if (classes.size < query.rows || (query.rows && !classes.data) ||
      (share_count && (!shares || share_count < query.rows)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNClassifier::predict: insufficient output");
  if (!query.rows) return DATAMUNGE_OK;
  if (share_count)
    for (size_t i = 0; i < query.rows; ++i)
      if (shares[i].size < model->class_count || !shares[i].data)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNClassifier::predict: insufficient vote output");

  VoteSearch work;
  DATAMUNGE_TRY(init_votes(model, &work));
  for (size_t i = 0; i < query.rows; ++i) {
    *datamunge_vec_sz_at(classes, i) = classify(model, &work, datamunge_stats_knn_row_view(query, i),
        multipliers, SIZE_MAX);
    if (share_count)
      for (size_t c = 0; c < model->class_count; ++c) *datamunge_vec_f64_at(shares[i], c) = work.votes[c];
  }
  clear_votes(&work);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_KNNClassifier_kneighbors(const datamunge_stats_KNNClassifier* model,
    datamunge_cvec_f64 multipliers, datamunge_cmat_f64 query, const datamunge_stats_KNNNeighborOutput* out,
    size_t output_count) {
  DATAMUNGE_TRY(check_query(model, multipliers, query));
  return datamunge_stats_knn_neighbors(model->predictors, query, model->options.metric, model->options.k,
      multipliers, out, output_count, "KNNClassifier::kneighbors");
}

datamunge_status datamunge_stats_KNNClassifier_loo_accuracy_path(const datamunge_stats_KNNClassifier* model,
    datamunge_stats_KNNClassifierLooScaling scaling, size_t max_k, datamunge_vec_f64 out) {
  if (!max_k) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNClassifier::loo_accuracy_path: max_k must be at least 1");
  DATAMUNGE_TRY(check_model(model));
  const datamunge_cmat_f64 X = model->predictors;
  if (max_k >= X.rows) max_k = X.rows - 1;
  if (scaling.size < X.cols || (X.cols && (!scaling.mean || !scaling.scale || !scaling.ss)) ||
      out.size < max_k || (max_k && !out.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNClassifier::loo_accuracy_path: insufficient buffers");

  double* mult = datamunge_calloc(X.cols, sizeof(*mult));
  if (!mult) return no_memory();
  VoteSearch work;
  const datamunge_status status = init_votes(model, &work);
  if (status == DATAMUNGE_OK) {
    for (size_t k = 0; k < max_k; ++k) *datamunge_vec_f64_at(out, k) = 0;
    for (size_t i = 0; i < X.rows; ++i) {
      const size_t actual = datamunge_cvec_sz_get(model->classes, i);
      datamunge_stats_detail_knn_loo_multipliers(scaling.mean, scaling.scale, scaling.ss, X, i,
          model->options.standardize, mult);
      const datamunge_stats_KnnRanked ranked = datamunge_stats_knn_search(&work.search, X,
          datamunge_stats_knn_row_view(X, i), model->options.metric, max_k, datamunge_cvec_f64_of(mult, X.cols), i);
      memset(work.votes, 0, model->class_count * sizeof(*work.votes));
      for (size_t k = 0; k < ranked.count; ++k) {
        add_vote(model, ranked, k, work.votes);
        if (winning_class(work.votes, model->class_count) == actual) *datamunge_vec_f64_at(out, k) += 1;
      }
    }
    for (size_t k = 0; k < max_k; ++k) *datamunge_vec_f64_at(out, k) /= (double)X.rows;
    clear_votes(&work);
  }
  datamunge_free(mult);
  return status;
}

/** @brief Checks the paired training classifications needed by both diagnostics. */
static datamunge_status check_comparison(datamunge_cvec_sz actual, datamunge_cvec_sz fitted) {
  if (!actual.size || actual.size != fitted.size || !actual.data || !fitted.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNClassifier: nonempty aligned class IDs required");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_KNNClassifier_training_accuracy(datamunge_cvec_sz actual,
    datamunge_cvec_sz fitted, double* out) {
  DATAMUNGE_TRY(check_comparison(actual, fitted));
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNClassifier::training_accuracy: missing output");
  size_t correct = 0;
  for (size_t i = 0; i < actual.size; ++i)
    correct += datamunge_cvec_sz_get(actual, i) == datamunge_cvec_sz_get(fitted, i);
  *out = (double)correct / (double)actual.size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_KNNClassifier_confusion_matrix(datamunge_cvec_sz actual,
    datamunge_cvec_sz fitted, datamunge_mat_f64 out) {
  DATAMUNGE_TRY(check_comparison(actual, fitted));
  if (!out.data || !out.rows || out.rows != out.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNClassifier::confusion_matrix: square output required");
  for (size_t i = 0; i < actual.size; ++i)
    if (datamunge_cvec_sz_get(actual, i) >= out.rows || datamunge_cvec_sz_get(fitted, i) >= out.cols)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNClassifier::confusion_matrix: class ID out of range");
  for (size_t i = 0; i < out.rows; ++i)
    for (size_t j = 0; j < out.cols; ++j) *datamunge_mat_f64_at(out, i, j) = 0;
  for (size_t i = 0; i < actual.size; ++i)
    *datamunge_mat_f64_at(out, datamunge_cvec_sz_get(actual, i), datamunge_cvec_sz_get(fitted, i)) += 1;
  return DATAMUNGE_OK;
}

/** @brief Draws one observed point series per class, in label order. */
static datamunge_status draw_observed(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_KNNClassificationPlot* input, double* x, double* y) {
  for (size_t c = 0; c < input->class_count; ++c) {
    size_t count = 0;
    for (size_t i = 0; i < input->actual.size; ++i) {
      if (datamunge_cvec_sz_get(input->actual, i) != c) continue;
      bool present = false;
      DATAMUNGE_TRY(input->coordinates(i, input->user, x + count, y + count, &present));
      count += present;
    }
    DATAMUNGE_TRY(datamunge_plot_points(plot, x, count, y, count, input->classes[c],
        datamunge_plot_class_color(c), 4));
    DATAMUNGE_TRY(datamunge_plot_marker(plot, datamunge_plot_class_marker(c)));
  }
  return DATAMUNGE_OK;
}

/** @brief Assigns the caption and axis labels of a classifier plot. */
static datamunge_status plot_labels(datamunge_plot_PlotBuilder* plot, const char* title,
    datamunge_text x, datamunge_text y) {
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, y);
}

datamunge_status datamunge_stats_KNNClassifier_plot_classification(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_KNNClassificationPlot* input) {
  if (!plot || !input || !input->classes || !input->class_count || !input->coordinates ||
      input->actual.size != input->predicted.size ||
      (input->actual.size && (!input->actual.data || !input->predicted.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNClassifier::plot_classification: invalid inputs");
  const size_t n = input->actual.size;
  double* xy = datamunge_calloc(n, 2 * sizeof(*xy));
  if (!xy) return no_memory();
  double* x = xy, *y = xy + n;
  datamunge_status status = draw_observed(plot, input, x, y);
  if (status != DATAMUNGE_OK) goto done;
  size_t count = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t actual = datamunge_cvec_sz_get(input->actual, i), predicted = datamunge_cvec_sz_get(input->predicted, i);
    if (actual == SIZE_MAX || predicted == SIZE_MAX || actual == predicted) continue;
    bool present = false;
    status = input->coordinates(i, input->user, x + count, y + count, &present);
    if (status != DATAMUNGE_OK) goto done;
    count += present;
  }
  if (count) {
    status = datamunge_plot_points(plot, x, count, y, count, datamunge_text_of("misclassified"),
        (datamunge_plot_RGB){15, 15, 15, 1}, 9);
    if (status != DATAMUNGE_OK) goto done;
  }
  status = plot_labels(plot, "KNN Classification", input->x_label, input->y_label);
done:
  datamunge_free(xy);
  return status;
}

/** @brief State shared by all prediction cells and training points in a decision-region plot. */
typedef struct DecisionContext {
  const datamunge_stats_KNNClassifier* model; /**< Borrowed classifier. */
  datamunge_cvec_f64 multipliers;             /**< Borrowed fitted inverse scales. */
  const datamunge_stats_KNNDecisionPlot* plot; /**< Selected axes. */
  VoteSearch work;                            /**< Reusable grid prediction workspace. */
} DecisionContext;

/** @brief Computes the votes for the cells on one horizontal grid row. */
static datamunge_status decision_row(void* user, const double* x, size_t n, double y, size_t* out, size_t* done) {
  DecisionContext* ctx = user;
  double query[2];
  query[ctx->plot->y_feature] = y;
  for (size_t i = 0; i < n; ++i) {
    query[ctx->plot->x_feature] = x[i];
    out[i] = classify(ctx->model, &ctx->work, datamunge_cvec_f64_of(query, 2), ctx->multipliers, SIZE_MAX);
  }
  *done = n;
  return DATAMUNGE_OK;
}

/** @brief Reads raw training coordinates for the selected decision-region axes. */
static datamunge_status training_point(size_t row, void* user, double* x, double* y, bool* present) {
  const DecisionContext* ctx = user;
  *x = datamunge_cmat_f64_get(ctx->model->predictors, row, ctx->plot->x_feature);
  *y = datamunge_cmat_f64_get(ctx->model->predictors, row, ctx->plot->y_feature);
  *present = true;
  return DATAMUNGE_OK;
}

/** @brief Determines padded automatic bounds or copies explicit decision-region limits. */
static datamunge_status decision_limits(const datamunge_stats_KNNDecisionPlot* input, double box[4]) {
  if (input->limits) {
    for (size_t i = 0; i < 4; ++i) box[i] = input->limits[i];
  } else {
    if (input->minimum.size != 2 || input->maximum.size != 2 || !input->minimum.data || !input->maximum.data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNClassifier::plot_decision_regions: missing feature bounds");
    const double x_min = datamunge_cvec_f64_get(input->minimum, input->x_feature);
    const double x_max = datamunge_cvec_f64_get(input->maximum, input->x_feature);
    const double y_min = datamunge_cvec_f64_get(input->minimum, input->y_feature);
    const double y_max = datamunge_cvec_f64_get(input->maximum, input->y_feature);
    const double dx = fmax(1e-6, (x_max - x_min) * 0.05), dy = fmax(1e-6, (y_max - y_min) * 0.10);
    box[0] = x_min - dx;
    box[1] = x_max + dx;
    box[2] = y_min - dy;
    box[3] = y_max + dy;
  }
  if (!(box[1] > box[0] && box[3] > box[2]))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNClassifier::plot_decision_regions: limits must be increasing");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_KNNClassifier_plot_decision_regions(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_KNNClassifier* model, datamunge_cvec_f64 multipliers, const datamunge_stats_KNNDecisionPlot* input) {
  DATAMUNGE_TRY(check_model(model));
  if (model->predictors.cols != 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "KNNClassifier::plot_decision_regions: model must have exactly 2 predictors");
  if (!plot || !input || !input->classes || input->class_count != model->class_count ||
      input->x_feature >= 2 || input->y_feature >= 2 || input->x_feature == input->y_feature ||
      multipliers.size != 2 || !multipliers.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KNNClassifier::plot_decision_regions: invalid plot inputs");
  double box[4] = {0};
  DATAMUNGE_TRY(decision_limits(input, box));

  const size_t count = model->class_count, n = model->predictors.rows;
  datamunge_plot_RGB* fills = datamunge_calloc(count, sizeof(*fills));
  double* xy = datamunge_calloc(n, 2 * sizeof(*xy));
  datamunge_status status = DATAMUNGE_OK;
  if (!fills || !xy) {
    status = no_memory();
    goto done;
  }
  DecisionContext context = {.model = model, .multipliers = multipliers, .plot = input};
  status = init_votes(model, &context.work);
  if (status != DATAMUNGE_OK) goto done;
  for (size_t c = 0; c < count; ++c) fills[c] = datamunge_plot_tint(datamunge_plot_class_color(c), 0.8);
  status = datamunge_plot_add_class_regions(plot, decision_row, &context, box[0], box[1], box[2], box[3],
      input->resolution, fills, count);
  clear_votes(&context.work);
  if (status != DATAMUNGE_OK) goto done;

  const datamunge_stats_KNNClassificationPlot observations = {model->classes, {0}, input->classes, count,
      training_point, &context, input->x_label, input->y_label};
  status = draw_observed(plot, &observations, xy, xy + n);
  if (status != DATAMUNGE_OK) goto done;

  char title[64];
  datamunge_text_snprintf(title, sizeof(title), "k-NN decision regions (k = %zu)", model->options.k);
  status = plot_labels(plot, title, input->x_label, input->y_label);
done:
  datamunge_free(xy);
  datamunge_free(fills);
  return status;
}

datamunge_status datamunge_stats_knn_asymptotic_risk(double eta, size_t k, double* out) {
  if (!(eta >= 0 && eta <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knn_asymptotic_risk: eta must be in [0, 1]");
  if (!k) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knn_asymptotic_risk: k must be at least 1");
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knn_asymptotic_risk: missing output");
  double risk = 0;
  if (eta > 0 && eta < 1) {
    const double upper = lgamma((double)k + 1.0);
    const double log_eta = log(eta), log_not_eta = log1p(-eta);
    for (size_t b = 0;; ++b) {
      const size_t other = k - b;
      const double choose = upper - lgamma((double)b + 1.0) - lgamma((double)other + 1.0);
      const double probability = exp(choose + (double)b * log_eta + (double)other * log_not_eta);
      if (b < other) risk += eta * probability;
      else if (b > other) risk += (1 - eta) * probability;
      else risk += 0.5 * probability;
      if (b == k) break;
    }
  }
  *out = risk;
  return DATAMUNGE_OK;
}
