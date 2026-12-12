/** @file nested_cross_validation.c
 *  @brief Native nested fold scheduling, model selection and held-out evaluation.
 */
#include <datamunge/stats/nested_cross_validation.h>
#include <datamunge/base/alloc.h>
#include <datamunge/nn/validation.h>
#include <datamunge/random/random.h>

#include <float.h>
#include <math.h>
#include <string.h>

/** @brief Scratch and callback state reused across partitions. */
typedef struct Workspace {
  const datamunge_stats_NestedCandidate* candidates; /**< Borrowed candidate callbacks. */
  size_t count;                                      /**< Number of candidates. */
  datamunge_stats_NestedLoss loss;                     /**< Optional user score. */
  void* loss_context;                                 /**< Borrowed score state. */
  double* training_x;                                 /**< Largest outer training design. */
  double* training_y;                                 /**< Largest outer training response. */
  double* x;                                          /**< Inner training plus query design, or outer query design. */
  double* y;                                          /**< Inner training plus validation outcomes, or outer test outcomes. */
  double* predicted;                                  /**< Caller-filled prediction buffer. */
  long double* scores;                                /**< Per-candidate tuning totals. */
} Workspace;

/** @brief Seed and callback for one fold-construction call. */
typedef struct Shuffle {
  datamunge_stats_NestedShuffle permute; /**< Alternate seeded permutation. */
  uint64_t seed;                        /**< Partition seed. */
  void* context;                        /**< Borrowed permutation state. */
} Shuffle;

/** @brief Forwards the current partition seed to the caller's permutation.
 *  @param rows,count Borrowed row indices and length.
 *  @param context Borrowed Shuffle storing the partition seed.
 *  @return Callback status. */
static datamunge_status seeded_shuffle(size_t* rows, size_t count, void* context) {
  const Shuffle* shuffle = context;
  return shuffle->permute(rows, count, shuffle->seed, shuffle->context);
}

/** @brief Makes one balanced partition using the native validation library.
 *  @param rows,k Row and fold counts.
 *  @param seed Split seed.
 *  @param options Shuffling controls.
 *  @param out Receives the owned folds.
 *  @return Native fold construction or shuffle status. */
static datamunge_status make_folds(size_t rows, int k, uint64_t seed,
    const datamunge_stats_NestedCVOptions* options, datamunge_nn_Folds* out) {
  Shuffle shuffle = {options->permute, seed, options->shuffle_context};
  return datamunge_nn_kfold(rows, k, seed, options->shuffle, options->permute ? seeded_shuffle : NULL, &shuffle, out);
}

/** @brief Copies design rows into packed storage in their supplied order.
 *  @param x Source design.
 *  @param rows Indices in the source design.
 *  @param out Writable packed row-major storage.
 *  @return View of the copied rows. */
static datamunge_cmat_f64 gather_matrix(datamunge_cmat_f64 x, datamunge_cvec_sz rows, double* out) {
  for (size_t i = 0; i < rows.size; ++i) {
    const size_t row = datamunge_cvec_sz_get(rows, i);
    if (x.col_stride == 1)
      memcpy(out + i * x.cols, x.data + (ptrdiff_t)row * x.row_stride, x.cols * sizeof *out);
    else
      for (size_t j = 0; j < x.cols; ++j)
        out[i * x.cols + j] = datamunge_cmat_f64_get(x, row, j);
  }
  return datamunge_cmat_f64_of(out, rows.size, x.cols);
}

/** @brief Copies response rows into packed storage in their supplied order.
 *  @param y Source outcomes.
 *  @param rows Indices in the source outcomes.
 *  @param out Writable packed storage.
 *  @return View of the copied outcomes. */
static datamunge_cvec_f64 gather_response(datamunge_cvec_f64 y, datamunge_cvec_sz rows, double* out) {
  for (size_t i = 0; i < rows.size; ++i)
    out[i] = datamunge_cvec_f64_get(y, datamunge_cvec_sz_get(rows, i));
  return datamunge_cvec_f64_of(out, rows.size);
}

/** @brief Converts a score to double after verifying the reporting range.
 *  @param value Score before rounding.
 *  @param out Receives the rounded score.
 *  @return DATAMUNGE_OK or DATAMUNGE_DOMAIN_ERROR. */
static datamunge_status finite_loss(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "nested cross-validation: loss is outside finite range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/** @brief Predicts into the reused workspace, detecting callback omissions during scoring.
 *  @param work Candidate callbacks and writable prediction slots.
 *  @param candidate Index of the selected callback.
 *  @param train,response,test Packed callback arguments.
 *  @param first Whether this is the first callback for the partition.
 *  @return Callback status. */
static datamunge_status predict(const Workspace* work, size_t candidate, datamunge_cmat_f64 train,
    datamunge_cvec_f64 response, datamunge_cmat_f64 test, int first) {
  for (size_t i = 0; i < test.rows; ++i)
    work->predicted[i] = NAN;
  const datamunge_stats_NestedCandidate* c = &work->candidates[candidate];
  return c->predict(train, response, test, first, datamunge_vec_f64_of(work->predicted, test.rows), c->context);
}

/** @brief Scores held-out rows in order using the eventual number of evaluation rows.
 *  @param work Current model predictions and optional loss callback.
 *  @param observed Held-out outcomes with the same row order as the predictions.
 *  @param denominator Number of rows contributing to the eventual score.
 *  @param out Receives the partial loss.
 *  @return DATAMUNGE_OK, DATAMUNGE_DOMAIN_ERROR, or the callback status. */
static datamunge_status weighted_loss(const Workspace* work, datamunge_cvec_f64 observed, size_t denominator,
                                       long double* out) {
  const long double total_rows = (long double)denominator;
  long double sum = 0;
  for (size_t i = 0; i < observed.size; ++i) {
    const double predicted = work->predicted[i];
    if (!isfinite(predicted))
      return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "nested cross-validation: nonfinite prediction");
    const double truth = observed.data[i];
    long double value;
    if (work->loss) {
      double custom = NAN;
      DATAMUNGE_TRY(work->loss(truth, predicted, &custom, work->loss_context));
      value = custom;
    } else {
      const long double difference = (long double)truth - predicted;
      value = difference * difference;
    }
    double finite = 0.0;
    DATAMUNGE_TRY(finite_loss(value, &finite));
    /* Materialize both operands before dividing, including on TinyCC. */
    const long double term = (long double)finite;
    sum += term / total_rows;
  }
  *out = sum;
  return DATAMUNGE_OK;
}

/** @brief Reuses the inner data and splits when scoring all candidates.
 *  @param work Reusable gathering and scoring workspace.
 *  @param train,response Outer training data.
 *  @param folds Inner partitions in evaluation order.
 *  @param out Receives one tuning loss per candidate.
 *  @return Fit or scoring status. */
static datamunge_status tune(const Workspace* work, datamunge_cmat_f64 train, datamunge_cvec_f64 response,
                             const datamunge_nn_Folds* folds, double* out) {
  for (size_t c = 0; c < work->count; ++c)
    work->scores[c] = 0;
  for (size_t k = 0; k < folds->size; ++k) {
    const datamunge_nn_Fold fold = folds->data[k];
    const datamunge_cmat_f64 x = gather_matrix(train, fold.training, work->x);
    const datamunge_cmat_f64 query = gather_matrix(train, fold.validation, work->x + x.rows * x.cols);
    const datamunge_cvec_f64 y = gather_response(response, fold.training, work->y);
    const datamunge_cvec_f64 actual = gather_response(response, fold.validation, work->y + y.size);
    for (size_t c = 0; c < work->count; ++c) {
      long double inner;
      DATAMUNGE_TRY(predict(work, c, x, y, query, c == 0));
      DATAMUNGE_TRY(weighted_loss(work, actual, response.size, &inner));
      work->scores[c] += inner;
    }
  }
  for (size_t c = 0; c < work->count; ++c)
    DATAMUNGE_TRY(finite_loss(work->scores[c], &out[c]));
  return DATAMUNGE_OK;
}

/** @brief Tunes and refits one outer fold and accumulates its unrounded contribution.
 *  @param work Reusable fit workspace.
 *  @param x,y Original design and outcomes.
 *  @param fold Outer partition.
 *  @param seed Inner split seed.
 *  @param options Inner fold count and shuffle controls.
 *  @param result Receives the fold's held-out rows, score and winning candidate.
 *  @param predictions Receives the held-out predictions by original row.
 *  @param overall Accumulator of row-weighted outer loss.
 *  @return Partition, fit or scoring status. */
static datamunge_status fit_fold(const Workspace* work, datamunge_cmat_f64 x, datamunge_cvec_f64 y,
    datamunge_nn_Fold fold, uint64_t seed, const datamunge_stats_NestedCVOptions* options,
    datamunge_stats_NestedCVFold* result, double* predictions, long double* overall) {
  const datamunge_cmat_f64 train = gather_matrix(x, fold.training, work->training_x);
  const datamunge_cvec_f64 response = gather_response(y, fold.training, work->training_y);
  datamunge_nn_Folds inner = {0};
  DATAMUNGE_TRY(make_folds(train.rows, options->inner_folds, seed, options, &inner));
  datamunge_status status = tune(work, train, response, &inner, result->inner_loss);
  datamunge_nn_Folds_clear(&inner);
  if (status != DATAMUNGE_OK)
    return status;

  size_t best = 0;
  for (size_t c = 1; c < work->count; ++c)
    if (result->inner_loss[c] < result->inner_loss[best])
      best = c;
  const datamunge_cmat_f64 test = gather_matrix(x, fold.validation, work->x);
  DATAMUNGE_TRY(predict(work, best, train, response, test, 1));
  const datamunge_cvec_f64 observed = gather_response(y, fold.validation, work->y);
  long double mean;
  DATAMUNGE_TRY(weighted_loss(work, observed, observed.size, &mean));
  for (size_t i = 0; i < observed.size; ++i) {
    const size_t row = datamunge_cvec_sz_get(fold.validation, i);
    result->test_rows[i] = row;
    predictions[row] = work->predicted[i];
  }
  const long double fold_rows = (long double)observed.size;
  const long double total_rows = (long double)x.rows;
  *overall += mean * (fold_rows / total_rows);
  result->selected_index = best;
  const datamunge_stats_NestedCandidate* selected = &work->candidates[best];
  if (selected->label) {
    const datamunge_text label = selected->label(selected->context);
    if (label.size && !label.data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nested cross-validation: missing candidate label");
    if (label.size) {
      DATAMUNGE_TRY(datamunge_text_dup(label, &result->selected_name));
      result->name_size = label.size;
    }
  }
  return finite_loss(mean, &result->test_loss);
}

void datamunge_stats_NestedCVResult_clear(datamunge_stats_NestedCVResult* result) {
  if (!result)
    return;
  for (size_t i = 0; i < result->fold_count; ++i) {
    datamunge_free(result->folds[i].test_rows);
    datamunge_free(result->folds[i].inner_loss);
    datamunge_free(result->folds[i].selected_name);
  }
  datamunge_free(result->folds);
  datamunge_free(result->predictions);
  *result = (datamunge_stats_NestedCVResult){0};
}

/** @brief Tests configuration and source inputs before allocating fit results.
 *  @param x,y Original design and outcomes.
 *  @param candidates,count Candidate callback array and length.
 *  @param options Fold geometry.
 *  @return Nonzero if all required inputs are present and finite. */
static int valid_input(datamunge_cmat_f64 x, datamunge_cvec_f64 y, const datamunge_stats_NestedCandidate* candidates,
    size_t count, const datamunge_stats_NestedCVOptions* options) {
  if (!x.data || !x.cols || !y.data || y.size != x.rows || !candidates || !count ||
      options->outer_folds < 2 || (size_t)options->outer_folds > x.rows || options->inner_folds < 2)
    return 0;
  for (size_t c = 0; c < count; ++c)
    if (!candidates[c].predict)
      return 0;
  for (size_t i = 0; i < x.rows; ++i)
    for (size_t j = 0; j < x.cols; ++j)
      if (!isfinite(datamunge_cmat_f64_get(x, i, j)))
        return 0;
  for (size_t i = 0; i < y.size; ++i)
    if (!isfinite(datamunge_cvec_f64_get(y, i)))
      return 0;
  return 1;
}

datamunge_status datamunge_stats_nested_cross_validate(datamunge_cmat_f64 predictors, datamunge_cvec_f64 response,
    const datamunge_stats_NestedCandidate* candidates, size_t count, const datamunge_stats_NestedCVOptions* options,
    datamunge_stats_NestedLoss loss, void* loss_context, datamunge_stats_NestedCVResult* out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nested cross-validation: missing output");
  *out = (datamunge_stats_NestedCVResult){0};
  const datamunge_stats_NestedCVOptions defaults = {5, 4, 1, 1, NULL, NULL};
  if (!options)
    options = &defaults;
  if (predictors.cols && predictors.rows > SIZE_MAX / sizeof(double) / predictors.cols)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "nested cross-validation: workspace allocation");
  if (!valid_input(predictors, response, candidates, count, options))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nested cross-validation: invalid data, candidates or fold counts");
  const size_t n = predictors.rows, p = predictors.cols, k = (size_t)options->outer_folds;
  if ((size_t)options->inner_folds > n - (n / k + (n % k != 0)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nested cross-validation: inner folds exceed the smallest outer training size");
  const size_t max_training = n - n / k;

  datamunge_nn_Folds outer = {0};
  DATAMUNGE_TRY(make_folds(n, options->outer_folds, options->seed, options, &outer));
  Workspace work = {candidates, count, loss, loss_context, datamunge_calloc(max_training * p, sizeof(double)),
      datamunge_calloc(max_training, sizeof(double)), datamunge_calloc(n * p, sizeof(double)),
      datamunge_calloc(n, sizeof(double)), datamunge_calloc(n, sizeof(double)), datamunge_calloc(count, sizeof(long double))};
  datamunge_stats_NestedCVResult result = {n, datamunge_calloc(n, sizeof(double)), 0,
      datamunge_calloc(k, sizeof(datamunge_stats_NestedCVFold)), 0};
  datamunge_status status;
  if (!work.training_x || !work.training_y || !work.x || !work.y || !work.predicted || !work.scores ||
      !result.predictions || !result.folds) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "nested cross-validation: workspace allocation");
    goto done;
  }
  datamunge_random_MersenneTwister64 inner_seed;
  datamunge_random_MersenneTwister64_seed(&inner_seed, options->seed);
  long double overall = 0;
  for (size_t i = 0; i < k; ++i) {
    datamunge_stats_NestedCVFold* fold = &result.folds[i];
    fold->size = outer.data[i].validation.size;
    fold->test_rows = datamunge_calloc(fold->size, sizeof *fold->test_rows);
    fold->inner_loss = datamunge_calloc(count, sizeof *fold->inner_loss);
    ++result.fold_count;
    if (!fold->test_rows || !fold->inner_loss) {
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "nested cross-validation: fold allocation");
      goto done;
    }
    status = fit_fold(&work, predictors, response, outer.data[i], datamunge_random_MersenneTwister64_next(&inner_seed),
        options, fold, result.predictions, &overall);
    if (status != DATAMUNGE_OK)
      goto done;
  }
  status = finite_loss(overall, &result.mean_loss);

done:
  datamunge_free(work.scores);
  datamunge_free(work.predicted);
  datamunge_free(work.y);
  datamunge_free(work.x);
  datamunge_free(work.training_y);
  datamunge_free(work.training_x);
  datamunge_nn_Folds_clear(&outer);
  if (status == DATAMUNGE_OK)
    *out = result;
  else
    datamunge_stats_NestedCVResult_clear(&result);
  return status;
}
