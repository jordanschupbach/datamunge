/** @file adaboost.c
 *  @brief AdaBoost.M1 with decision stumps (see adaboost.h).
 */
#include <datamunge/algorithms/adaboost.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Stable merge sort of row indices by a single feature.
 *  @param order Row indices to sort in place.
 *  @param tmp Merge workspace of n indices.
 *  @param n Number of rows.
 *  @param x Packed predictor matrix.
 *  @param cols Number of predictors.
 *  @param j Feature to sort on.
 */
static void sort_rows(size_t* order, size_t* tmp, size_t n, const double* x, size_t cols, size_t j) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      size_t mid = lo + width < n ? lo + width : n;
      size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi) {
        if (x[order[b] * cols + j] < x[order[a] * cols + j]) tmp[k++] = order[b++];
        else tmp[k++] = order[a++];
      }
      while (a < mid) tmp[k++] = order[a++];
      while (b < hi) tmp[k++] = order[b++];
    }
    memcpy(order, tmp, n * sizeof *order);
  }
}

/** @brief Running class weights and the best split in a threshold sweep. */
typedef struct stump_search {
  double left_pos;   /**< Positive weight on the lower side of the threshold. */
  double left_neg;   /**< Negative weight on the lower side of the threshold. */
  double pos_total;  /**< Total positive weight. */
  double neg_total;  /**< Total negative weight. */
  double best_error; /**< Best weighted error seen so far. */
  datamunge_algorithms_DecisionStump best; /**< Earliest stump attaining that error. */
} stump_search;

/** @brief Tests each polarity at a candidate threshold and retains the best.
 *  @param s Running weights and incumbent split.
 *  @param j Feature index.
 *  @param thr Candidate threshold.
 */
static void consider(stump_search* s, size_t j, double thr) {
  const double err_plus = s->left_neg + (s->pos_total - s->left_pos);
  const double err_minus = s->left_pos + (s->neg_total - s->left_neg);
  if (err_plus < s->best_error) {
    s->best_error = err_plus;
    s->best.feature = j;
    s->best.threshold = thr;
    s->best.polarity = 1;
    s->best.alpha = 0.0;
  }
  if (err_minus < s->best_error) {
    s->best_error = err_minus;
    s->best.feature = j;
    s->best.threshold = thr;
    s->best.polarity = -1;
    s->best.alpha = 0.0;
  }
}

/** @brief Scans thresholds of each feature after stable sorting.
 *  @param x Packed predictor matrix, already checked for NaN.
 *  @param n Number of complete rows.
 *  @param dim Number of predictors.
 *  @param y Row labels.
 *  @param w Row weights.
 *  @param order Order workspace of n elements.
 *  @param tmp Merge workspace of n elements.
 *  @param best_error Receives the winning split error.
 *  @return The winning stump, or a default stump if there are no candidates.
 */
static datamunge_algorithms_DecisionStump train_stump(const double* x, size_t n, size_t dim, const int* y,
                                                      const double* w, size_t* order, size_t* tmp,
                                                      double* best_error) {
  stump_search s;
  s.best.feature = 0;
  s.best.threshold = 0.0;
  s.best.polarity = 1;
  s.best.alpha = 0.0;
  s.best_error = INFINITY;
  s.pos_total = 0.0;
  s.neg_total = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (y[i] > 0) s.pos_total += w[i];
    else s.neg_total += w[i];
  }
  for (size_t j = 0; n > 0 && j < dim; ++j) {
    for (size_t i = 0; i < n; ++i) order[i] = i;
    sort_rows(order, tmp, n, x, dim, j);
    s.left_pos = 0.0;
    s.left_neg = 0.0;
    consider(&s, j, x[order[0] * dim + j] - 1.0);
    size_t k = 0;
    while (k < n) {
      const double v = x[order[k] * dim + j];
      for (; k < n && x[order[k] * dim + j] == v; ++k) {
        if (y[order[k]] > 0) s.left_pos += w[order[k]];
        else s.left_neg += w[order[k]];
      }
      consider(&s, j, k < n ? 0.5 * (v + x[order[k] * dim + j]) : v);
    }
  }
  *best_error = s.best_error;
  return s.best;
}

/** @brief Rejects NaN predictors, which have no position in the threshold sweep.
 *  @param features Packed predictor matrix.
 *  @param rows Number of training rows.
 *  @param cols Number of predictors.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR for an oversized matrix, or DATAMUNGE_INVALID_ARGUMENT for NaN.
 */
static datamunge_status check_predictors(const double* features, size_t rows, size_t cols) {
  if (rows && cols > SIZE_MAX / sizeof(*features) / rows)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "adaboost: feature matrix is too large");
  const size_t count = rows * cols;
  for (size_t i = 0; i < count; ++i)
    if (isnan(features[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "adaboost: predictors must not contain NaN");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_adaboost_train_stump(const double* features, size_t rows, size_t cols,
                                                           const int* labels, const double* weights,
                                                           datamunge_algorithms_DecisionStump* out, double* best_error) {
  DATAMUNGE_TRY(check_predictors(features, rows, cols));
  size_t* order = NULL;
  size_t* tmp = NULL;
  if (cols > 0 && rows > 0) {
    order = datamunge_alloc(rows * sizeof *order);
    tmp = datamunge_alloc(rows * sizeof *tmp);
    if (!order || !tmp) {
      datamunge_free(order);
      datamunge_free(tmp);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "adaboost: out of memory");
    }
  }
  *out = train_stump(features, rows, cols, labels, weights, order, tmp, best_error);
  datamunge_free(order);
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_AdaBoostModel_free(datamunge_algorithms_AdaBoostModel* model) {
  if (!model) return;
  datamunge_free(model->stumps);
  datamunge_free(model->training_error);
  datamunge_free(model->weak_error);
  model->stumps = NULL;
  model->training_error = NULL;
  model->weak_error = NULL;
  model->rounds = 0;
}

datamunge_status datamunge_algorithms_adaboost_train(const double* features, size_t rows, size_t cols,
                                                     const int* labels, size_t label_count, size_t num_rounds,
                                                     datamunge_algorithms_AdaBoostModel* out) {
  memset(out, 0, sizeof *out);
  if (rows != label_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "adaboost: size mismatch");
  const size_t n = rows;
  if (n == 0) return DATAMUNGE_OK;
  if (num_rounds) DATAMUNGE_TRY(check_predictors(features, rows, cols));

  size_t cap = 0;
  double* w = datamunge_alloc(n * sizeof *w);
  double* score = datamunge_alloc(n * sizeof *score);
  size_t* order = datamunge_alloc(n * sizeof *order);
  size_t* tmp = datamunge_alloc(n * sizeof *tmp);
  datamunge_status status = DATAMUNGE_OK;
  if (!w || !score || !order || !tmp) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "adaboost: out of memory");
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    w[i] = 1.0 / (double)n;
    score[i] = 0.0;
  }

  for (size_t t = 0; t < num_rounds; ++t) {
    double eps = 0.0;
    datamunge_algorithms_DecisionStump stump = train_stump(features, n, cols, labels, w, order, tmp, &eps);
    if (eps >= 0.5) break;

    const double eps_floor = 1e-12;
    const double safe_eps = eps < eps_floor ? eps_floor : eps;
    stump.alpha = 0.5 * log((1.0 - safe_eps) / safe_eps);
    if (out->rounds == cap) {
      size_t ncap = cap ? 2 * cap : 8;
      datamunge_algorithms_DecisionStump* s = datamunge_realloc(out->stumps, ncap * sizeof *s);
      if (s) out->stumps = s;
      double* te = datamunge_realloc(out->training_error, ncap * sizeof *te);
      if (te) out->training_error = te;
      double* we = datamunge_realloc(out->weak_error, ncap * sizeof *we);
      if (we) out->weak_error = we;
      if (!s || !te || !we) {
        status = datamunge_error(DATAMUNGE_NO_MEMORY, "adaboost: out of memory");
        goto done;
      }
      cap = ncap;
    }
    out->stumps[out->rounds] = stump;
    out->weak_error[out->rounds] = eps;

    double norm = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const int h = datamunge_algorithms_DecisionStump_classify(&stump, features + i * cols);
      w[i] *= exp(-stump.alpha * (double)labels[i] * (double)h);
      norm += w[i];
    }
    if (norm > 0.0)
      for (size_t i = 0; i < n; ++i) w[i] /= norm;

    size_t wrong = 0;
    for (size_t i = 0; i < n; ++i) {
      score[i] += stump.alpha * (double)datamunge_algorithms_DecisionStump_classify(&stump, features + i * cols);
      if ((score[i] >= 0.0 ? 1 : -1) != labels[i]) ++wrong;
    }
    out->training_error[out->rounds] = (double)wrong / (double)n;
    ++out->rounds;
    if (eps < eps_floor) break;
  }

done:
  datamunge_free(w);
  datamunge_free(score);
  datamunge_free(order);
  datamunge_free(tmp);
  if (status != DATAMUNGE_OK) datamunge_algorithms_AdaBoostModel_free(out);
  return status;
}

datamunge_status datamunge_algorithms_adaboost_margin(const datamunge_algorithms_DecisionStump* stumps, size_t count,
                                                      const double* x, size_t x_size, double* out) {
  double s = 0.0;
  for (size_t t = 0; t < count; ++t) {
    if (stumps[t].feature >= x_size)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "adaboost: feature index out of range");
    s += stumps[t].alpha * (double)datamunge_algorithms_DecisionStump_classify(&stumps[t], x);
  }
  *out = s;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_adaboost_predict(const datamunge_algorithms_DecisionStump* stumps, size_t count,
                                                       const double* x, size_t x_size, int* out) {
  double m = 0.0;
  DATAMUNGE_TRY(datamunge_algorithms_adaboost_margin(stumps, count, x, x_size, &m));
  *out = m >= 0.0 ? 1 : -1;
  return DATAMUNGE_OK;
}
