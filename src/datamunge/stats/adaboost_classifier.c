/** @file adaboost_classifier.c
 *  @brief Native AdaBoost classifier, diagnostics and exact decision regions.
 */
#include <datamunge/stats/adaboost_classifier.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/palette.h>

#include <math.h>
#include <stdlib.h>

/** @brief Short name for the native classifier. */
typedef datamunge_stats_AdaBoostClassifier Model;
/** @brief Split and vote weight of a weak learner. */
typedef datamunge_algorithms_DecisionStump Stump;

/** @brief Owns the trained ensemble and the two-feature plotting ranges. */
struct datamunge_stats_AdaBoostClassifier {
  datamunge_algorithms_AdaBoostModel ensemble; /**< Trained learners and errors. */
  size_t features;                           /**< Width of the resolved design. */
  double minima[2];                          /**< Training minima when features == 2. */
  double maxima[2];                          /**< Training maxima when features == 2. */
};

/** @brief Reports a mismatched shape or absent required buffer. */
static datamunge_status invalid_view(void) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AdaBoostClassifier: incompatible input or output shape");
}

/** @brief Reports an unrepresentable allocation shape. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "AdaBoostClassifier: dimensions are too large");
}

/** @brief Reports unavailable native storage. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "AdaBoostClassifier: out of memory");
}

datamunge_status datamunge_stats_AdaBoostClassifier_check_rounds(size_t rounds) {
  if (rounds == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AdaBoostClassifier: n_rounds must be at least 1");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_AdaBoostClassifier_fit(
    datamunge_cmat_f64 x, datamunge_cvec_i32 y, size_t rounds, datamunge_stats_AdaBoostClassifier** out) {
  if (!out) return invalid_view();
  *out = NULL;
  DATAMUNGE_TRY(datamunge_stats_AdaBoostClassifier_check_rounds(rounds));
  if (y.size != x.rows || (x.rows && (!y.data || (x.cols && !x.data)))) return invalid_view();
  if (x.rows > SIZE_MAX / sizeof(double) || x.rows > SIZE_MAX / sizeof(size_t) ||
      x.rows > SIZE_MAX / sizeof(int) || (x.rows && x.cols > SIZE_MAX / sizeof(double) / x.rows))
    return too_large();

  unsigned classes = 0;
  for (size_t i = 0; i < y.size; ++i) {
    const int32_t label = datamunge_cvec_i32_get(y, i);
    if (label != -1 && label != 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AdaBoostClassifier: labels must be -1 or +1");
    classes |= label < 0 ? 1u : 2u;
  }
  if (classes != 3u)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, y.size ?
        "AdaBoostClassifier: response must have exactly 2 classes, found 1" :
        "AdaBoostClassifier: response must have exactly 2 classes, found 0");

  Model* model = datamunge_alloc(sizeof *model);
  int* labels = datamunge_alloc(x.rows * sizeof *labels);
  const int packed = x.col_stride == 1 && x.row_stride >= 0 && (size_t)x.row_stride == x.cols;
  double* copy = !packed && x.cols ? datamunge_alloc(x.rows * x.cols * sizeof *copy) : NULL;
  if (!model || !labels || (!packed && x.cols && !copy)) {
    datamunge_free(model);
    datamunge_free(labels);
    datamunge_free(copy);
    return no_memory();
  }

  model->features = x.cols;
  for (size_t i = 0; i < x.rows; ++i) {
    labels[i] = (int)datamunge_cvec_i32_get(y, i);
    if (copy)
      for (size_t j = 0; j < x.cols; ++j) copy[i * x.cols + j] = datamunge_cmat_f64_get(x, i, j);
  }

  if (x.cols == 2) {
    for (size_t j = 0; j < 2; ++j) {
      double lo = INFINITY, hi = -INFINITY;
      for (size_t i = 0; i < x.rows; ++i) {
        const double value = datamunge_cmat_f64_get(x, i, j);
        if (value < lo) lo = value;
        if (hi < value) hi = value;
      }
      model->minima[j] = lo;
      model->maxima[j] = hi;
    }
  }

  const datamunge_status status = datamunge_algorithms_adaboost_train(copy ? copy : x.data, x.rows, x.cols,
      labels, x.rows, rounds, &model->ensemble);
  datamunge_free(labels);
  datamunge_free(copy);
  if (status != DATAMUNGE_OK) {
    datamunge_free(model);
    return status;
  }
  *out = model;
  return DATAMUNGE_OK;
}

void datamunge_stats_AdaBoostClassifier_free(datamunge_stats_AdaBoostClassifier* model) {
  if (!model) return;
  datamunge_algorithms_AdaBoostModel_free(&model->ensemble);
  datamunge_free(model);
}

datamunge_stats_AdaBoostEnsembleView datamunge_stats_AdaBoostClassifier_ensemble(const datamunge_stats_AdaBoostClassifier* model) {
  return (datamunge_stats_AdaBoostEnsembleView){model->ensemble.stumps, model->ensemble.training_error,
      model->ensemble.weak_error, model->ensemble.rounds};
}

datamunge_status datamunge_stats_AdaBoostClassifier_history(
    const datamunge_stats_AdaBoostClassifier* model, datamunge_stats_AdaBoostRound* out, size_t count) {
  if (!model || count != model->ensemble.rounds || (count && !out)) return invalid_view();
  double bound = 1.0;
  for (size_t t = 0; t < count; ++t) {
    const double error = model->ensemble.weak_error[t];
    const double z = 2.0 * sqrt(error * (1.0 - error));
    bound *= z;
    out[t] = (datamunge_stats_AdaBoostRound){model->ensemble.stumps[t], error, z, bound,
                                          model->ensemble.training_error[t]};
  }
  return DATAMUNGE_OK;
}

/** @brief Tests the prediction shape; an empty matrix may have no buffer. */
static int valid_design(const Model* model, datamunge_cmat_f64 x) {
  return model && x.cols == model->features && (!x.rows || !x.cols || x.data);
}

/** @brief Tests whether labels are available for all prediction rows. */
static int matching_labels(datamunge_cmat_f64 x, datamunge_cvec_i32 y) {
  return y.size == x.rows && (!y.size || y.data);
}

/** @brief Tests the output length and buffer. */
static int matching_output(size_t size, datamunge_vec_f64 out) {
  return out.size == size && (!size || out.data);
}

/** @brief Interprets zero as the whole ensemble and caps a prefix at the fitted count. */
static size_t prefix(const Model* model, size_t rounds) {
  return rounds && rounds < model->ensemble.rounds ? rounds : model->ensemble.rounds;
}

/** @brief Predicts with a stump on a strided row. */
static int stump_vote(const Stump* stump, datamunge_cmat_f64 x, size_t row) {
  return datamunge_cmat_f64_get(x, row, stump->feature) <= stump->threshold ? stump->polarity : -stump->polarity;
}

/** @brief Accumulates the votes on one row in their training order. */
static double vote(const Model* model, datamunge_cmat_f64 x, size_t row, size_t rounds) {
  double score = 0.0;
  for (size_t t = 0; t < rounds; ++t) {
    const Stump* stump = &model->ensemble.stumps[t];
    score += stump->alpha * (double)stump_vote(stump, x, row);
  }
  return score;
}

/** @brief Maps a score to its encoded class, breaking ties toward +1. */
static int predicted_label(double score) { return score >= 0.0 ? 1 : -1; }

/** @brief Returns the wrong fraction, with zero error for an empty design. */
static double fraction_wrong(size_t wrong, size_t rows) { return rows ? (double)wrong / (double)rows : 0.0; }

datamunge_status datamunge_stats_AdaBoostClassifier_scores(
    const datamunge_stats_AdaBoostClassifier* model, datamunge_cmat_f64 x, size_t rounds, datamunge_vec_f64 out) {
  if (!valid_design(model, x) || !matching_output(x.rows, out)) return invalid_view();
  const size_t count = prefix(model, rounds);
  for (size_t i = 0; i < x.rows; ++i) *datamunge_vec_f64_at(out, i) = vote(model, x, i, count);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_AdaBoostClassifier_predict(
    const datamunge_stats_AdaBoostClassifier* model, datamunge_cmat_f64 x, datamunge_vec_i32 out) {
  if (!valid_design(model, x) || x.rows != out.size || (out.size && !out.data)) return invalid_view();
  for (size_t i = 0; i < x.rows; ++i) {
    const double score = vote(model, x, i, model->ensemble.rounds);
    *datamunge_vec_i32_at(out, i) = isnan(score) ? 0 : predicted_label(score);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_AdaBoostClassifier_round_predictions(
    const datamunge_stats_AdaBoostClassifier* model, datamunge_cmat_f64 x, size_t round, datamunge_vec_i32 out) {
  if (!valid_design(model, x) || x.rows != out.size || (out.size && !out.data)) return invalid_view();
  if (round >= model->ensemble.rounds)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "AdaBoostClassifier: stump index out of range");
  const Stump* stump = &model->ensemble.stumps[round];
  for (size_t i = 0; i < x.rows; ++i) *datamunge_vec_i32_at(out, i) = stump_vote(stump, x, i);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_AdaBoostClassifier_error(
    const datamunge_stats_AdaBoostClassifier* model, datamunge_cmat_f64 x, datamunge_cvec_i32 y, size_t rounds, double* out) {
  if (!valid_design(model, x) || !matching_labels(x, y) || !out) return invalid_view();
  const size_t count = prefix(model, rounds);
  size_t wrong = 0;
  for (size_t i = 0; i < x.rows; ++i)
    wrong += predicted_label(vote(model, x, i, count)) != datamunge_cvec_i32_get(y, i);
  *out = fraction_wrong(wrong, x.rows);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_AdaBoostClassifier_staged_error(
    const datamunge_stats_AdaBoostClassifier* model, datamunge_cmat_f64 x, datamunge_cvec_i32 y, datamunge_vec_f64 out) {
  if (!valid_design(model, x) || !matching_labels(x, y) || !matching_output(model->ensemble.rounds, out))
    return invalid_view();
  if (!out.size) return DATAMUNGE_OK;
  if (x.rows > SIZE_MAX / sizeof(double)) return too_large();
  double* score = x.rows ? datamunge_calloc(x.rows, sizeof *score) : NULL;
  if (x.rows && !score) return no_memory();
  for (size_t t = 0; t < out.size; ++t) {
    const Stump* stump = &model->ensemble.stumps[t];
    size_t wrong = 0;
    for (size_t i = 0; i < x.rows; ++i) {
      score[i] += stump->alpha * (double)stump_vote(stump, x, i);
      wrong += predicted_label(score[i]) != datamunge_cvec_i32_get(y, i);
    }
    *datamunge_vec_f64_at(out, t) = fraction_wrong(wrong, x.rows);
  }
  datamunge_free(score);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_AdaBoostClassifier_margins(
    const datamunge_stats_AdaBoostClassifier* model, datamunge_cmat_f64 x, datamunge_cvec_i32 y, size_t rounds, datamunge_vec_f64 out) {
  if (!valid_design(model, x) || !matching_labels(x, y) || !matching_output(x.rows, out))
    return invalid_view();
  const size_t count = prefix(model, rounds);
  double total = 0.0;
  for (size_t t = 0; t < count; ++t) total += model->ensemble.stumps[t].alpha;
  for (size_t i = 0; i < x.rows; ++i)
    *datamunge_vec_f64_at(out, i) = total > 0.0 ? datamunge_cvec_i32_get(y, i) * vote(model, x, i, count) / total : 0.0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_AdaBoostClassifier_importance(const datamunge_stats_AdaBoostClassifier* model, datamunge_vec_f64 out) {
  if (!model || !matching_output(model->features, out)) return invalid_view();
  for (size_t j = 0; j < out.size; ++j) *datamunge_vec_f64_at(out, j) = 0.0;
  double total = 0.0;
  for (size_t t = 0; t < model->ensemble.rounds; ++t) {
    const Stump* stump = &model->ensemble.stumps[t];
    *datamunge_vec_f64_at(out, stump->feature) += stump->alpha;
    total += stump->alpha;
  }
  if (total > 0.0)
    for (size_t j = 0; j < out.size; ++j) *datamunge_vec_f64_at(out, j) /= total;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_AdaBoostClassifier_region_limits(const datamunge_stats_AdaBoostClassifier* model, double out[4]) {
  if (!model || !out) return invalid_view();
  if (model->features != 2)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR,
        "AdaBoostClassifier::plot_decision_regions: the model must have exactly 2 predictors");
  for (size_t j = 0; j < 2; ++j) {
    const double width = model->maxima[j] - model->minima[j];
    const double pad = 0.05 * (width < 1e-9 ? 1e-9 : width);
    out[2 * j] = model->minima[j] - pad;
    out[2 * j + 1] = model->maxima[j] + pad;
  }
  return DATAMUNGE_OK;
}

/** @brief Compares finite or infinite numeric grid edges. */
static int compare_edges(const void* left, const void* right) {
  const double x = *(const double*)left, y = *(const double*)right;
  return (x > y) - (x < y);
}

/** @brief Sorts and deduplicates one axis, retaining the original two limits when unordered. */
static size_t unique_edges(double* edges, size_t count) {
  if (count > 2) qsort(edges, count, sizeof *edges, compare_edges);
  else if (edges[1] < edges[0]) {
    const double first = edges[0];
    edges[0] = edges[1];
    edges[1] = first;
  }
  size_t kept = 1;
  for (size_t i = 1; i < count; ++i)
    if (edges[i] != edges[kept - 1]) edges[kept++] = edges[i];
  return kept;
}

/** @brief Labels the center of one two-dimensional grid cell. */
static int cell_label(const Model* model, double x, double bottom, double top) {
  const double point[] = {x, 0.5 * (bottom + top)};
  return predicted_label(vote(model, datamunge_cmat_f64_of(point, 1, 2), 0, model->ensemble.rounds));
}

datamunge_status datamunge_stats_AdaBoostClassifier_regions(const datamunge_stats_AdaBoostClassifier* model,
    datamunge_stats_AdaBoostRegionCallback callback, void* user) {
  if (!callback) return invalid_view();
  double bounds[4];
  DATAMUNGE_TRY(datamunge_stats_AdaBoostClassifier_region_limits(model, bounds));
  if (model->ensemble.rounds > SIZE_MAX / (2 * sizeof(double)) - 2) return too_large();
  const size_t capacity = model->ensemble.rounds + 2;
  double* storage = datamunge_alloc(2 * capacity * sizeof *storage);
  if (!storage) return no_memory();
  double* xs = storage;
  double* ys = storage + capacity;
  double* axes[] = {xs, ys};
  size_t sizes[] = {2, 2};
  xs[0] = bounds[0];
  xs[1] = bounds[1];
  ys[0] = bounds[2];
  ys[1] = bounds[3];
  for (size_t t = 0; t < model->ensemble.rounds; ++t) {
    const Stump* stump = &model->ensemble.stumps[t];
    const size_t j = stump->feature;
    if (stump->threshold > bounds[2 * j] && stump->threshold < bounds[2 * j + 1])
      axes[j][sizes[j]++] = stump->threshold;
  }
  const size_t nx = unique_edges(xs, sizes[0]), ny = unique_edges(ys, sizes[1]);
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i + 1 < nx && status == DATAMUNGE_OK; ++i) {
    const double center = 0.5 * (xs[i] + xs[i + 1]);
    size_t j = 0;
    while (j + 1 < ny) {
      const int label = cell_label(model, center, ys[j], ys[j + 1]);
      size_t end = j + 1;
      while (end + 1 < ny && cell_label(model, center, ys[end], ys[end + 1]) == label) ++end;
      status = callback(user, xs[i], xs[i + 1], ys[j], ys[end], label);
      if (status != DATAMUNGE_OK) break;
      j = end;
    }
  }
  datamunge_free(storage);
  return status;
}

/** @brief Composites one class color channel over white at 16% opacity. */
static int pastel(int channel) { return (int)lround(255.0 - 0.16 * (255.0 - channel)); }

/** @brief Adds a solid region rectangle to the supplied plot builder. */
static datamunge_status draw_region(void* user, double xl, double xh, double yl, double yh, int label) {
  const datamunge_plot_RGB color = datamunge_plot_class_color(label > 0);
  const datamunge_plot_RGB fill = {pastel(color.r), pastel(color.g), pastel(color.b), 1.0};
  const double x[] = {xl, xh, xh, xl}, y[] = {yl, yl, yh, yh};
  return datamunge_plot_polygon(user, x, 4, y, 4, fill, true);
}

datamunge_status datamunge_stats_AdaBoostClassifier_plot_regions(
    const datamunge_stats_AdaBoostClassifier* model, const datamunge_text names[2], datamunge_plot_PlotBuilder* plot) {
  double limits[4];
  DATAMUNGE_TRY(datamunge_stats_AdaBoostClassifier_region_limits(model, limits));
  if (!plot || !plot->vt || !plot->vt->settings || !plot->vt->set_text || !plot->vt->add_series || !names)
    return invalid_view();
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, limits[0], limits[1]));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, limits[2], limits[3]));
  settings->show_grid = false;
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, names[0]));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, names[1]));
  return datamunge_stats_AdaBoostClassifier_regions(model, draw_region, plot);
}

datamunge_status datamunge_stats_AdaBoostClassifier_plot_points(
    datamunge_cmat_f64 x, datamunge_cvec_i32 y, const datamunge_text classes[2], datamunge_plot_PlotBuilder* plot) {
  if (x.cols != 2 || (x.rows && !x.data) || !matching_labels(x, y) || !classes ||
      !plot || !plot->vt || !plot->vt->add_series) return invalid_view();
  if (x.rows > SIZE_MAX / (2 * sizeof(double))) return too_large();
  double* px = x.rows ? datamunge_alloc(2 * x.rows * sizeof *px) : NULL;
  if (x.rows && !px) return no_memory();
  double* py = px ? px + x.rows : NULL;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t c = 0; c < 2 && status == DATAMUNGE_OK; ++c) {
    size_t n = 0;
    for (size_t i = 0; i < x.rows; ++i) {
      if ((datamunge_cvec_i32_get(y, i) > 0) != (c == 1)) continue;
      px[n] = datamunge_cmat_f64_get(x, i, 0);
      py[n++] = datamunge_cmat_f64_get(x, i, 1);
    }
    status = datamunge_plot_points(plot, px, n, py, n, classes[c], datamunge_plot_class_color(c), 3.5);
  }
  datamunge_free(px);
  return status;
}
