/** @file ranking_losses.c
 *  @brief Native stable ranking, NDCG, and pairwise and listwise loss formulas. */

#include <datamunge/base/alloc.h>
#include <datamunge/nn/host_storage.h>
#include <datamunge/nn/index.h>
#include <datamunge/nn/ranking_losses.h>
#include <math.h>

#include "dtype_impl.h"
#include "ops_impl.h"

/** @brief Read score, target, and output slots in ranking loss formulas. */
enum {
  SCORES = DATAMUNGE_NN_FORMULA_INPUT,  /**< Predicted scores. */
  TARGET,                               /**< Grades or pairwise weights. */
  RESULT = DATAMUNGE_NN_FORMULA_RESULT, /**< Loss and its intermediate values. */
  TEMP   = DATAMUNGE_NN_FORMULA_TEMP    /**< Second formula operand. */
};

/** @brief Check a nonempty matrix without accessing its values. */
static bool valid_matrix(datamunge_nn_FormulaLayout layout) {
  return layout.dtype >= 0 && layout.shape.rank == 2 && layout.shape.dims &&
         layout.shape.dims[0] > 0 && layout.shape.dims[1] > 0;
}

datamunge_status datamunge_nn_ranking_validate(
    datamunge_nn_FormulaLayout scores,
    datamunge_nn_FormulaLayout grades) {
  if (!valid_matrix(scores) || !valid_matrix(grades) ||
      scores.shape.dims[0] != grades.shape.dims[0] || scores.shape.dims[1] != grades.shape.dims[1])
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ranking requires matching nonempty [queries,docs] tensors");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_ranking_order(const double* values, size_t count, int64_t* out) {
  if (count == 0)
    return DATAMUNGE_OK;
  if (!values || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ranking: missing values or order output");
  for (size_t i = 0; i < count; ++i)
    if (!isfinite(values[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ranking values must be finite");
  return datamunge_nn_sort_indices(values, 1, count, count, DATAMUNGE_NN_FLOAT64, true, out);
}

double datamunge_nn_ranking_dcg(
    const double* gains,
    const size_t* order,
    const double* discount,
    size_t        count) {
  double value = 0.;
  for (size_t r = 0; r < count; ++r)
    value += gains[order[r]] * discount[r];
  return value;
}

/** @brief Check storage as the original CPU value conversion would. */
static datamunge_status check_storage(datamunge_nn_RankingMatrix matrix) {
  if (!matrix.host)
    return datamunge_error(
        DATAMUNGE_LOGIC_ERROR, "to_vector: transfer GPU tensors to an explicit CPU context first");
  if (!matrix.storage)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ranking: missing matrix storage");
  const datamunge_nn_TensorLayout view = matrix.layout;
  const datamunge_nn_HostLayout   host = {view.storage_bytes, view.strides, view.offset};
  size_t                          begin, end;
  return datamunge_nn_view_interval(
      host, datamunge_nn_dtype_size(view.dtype), view.shape, 2, &begin, &end);
}

/** @brief Read one row in logical order using the same scalar conversion as Tensor::to_vector. */
static void read_row(datamunge_nn_RankingMatrix matrix, int64_t row, size_t count, double* out) {
  const datamunge_nn_TensorLayout view       = matrix.layout;
  const unsigned char*            data       = matrix.storage;
  const size_t                    width      = datamunge_nn_dtype_size(view.dtype);
  const int64_t                   row_stride = view.strides ? view.strides[0] : view.shape[1];
  const size_t                    step = view.strides ? (size_t)view.strides[1] * width : width;
  size_t offset = ((size_t)view.offset + (size_t)row * (size_t)row_stride) * width;
  for (size_t i = 0; i < count; ++i, offset += step)
    out[i] = datamunge_nn_dtype_read_f64_inline(data + offset, view.dtype);
}

/** @brief Produce size-based ranks from the shared stable sort. */
static datamunge_status order_row(const double* values, size_t count, int64_t* work, size_t* out) {
  DATAMUNGE_TRY(datamunge_nn_ranking_order(values, count, work));
  for (size_t i = 0; i < count; ++i)
    out[i] = (size_t)work[i];
  return DATAMUNGE_OK;
}

/** @brief Reuse scratch storage between ranking queries. */
typedef struct RankingScratch {
  double*  labels;    /**< Current query's relevance grades. */
  double*  scores;    /**< Current predicted scores. */
  double*  discount;  /**< Fixed discount by rank. */
  double*  gain;      /**< Exponential gain per document. */
  size_t*  ideal;     /**< Ordering by descending grade. */
  size_t*  predicted; /**< Ordering by descending score. */
  size_t*  rank;      /**< Inverse predicted ordering. */
  int64_t* order;     /**< Temporary result of the shared sort. */
} RankingScratch;

/** @brief Validate rankings and obtain the ideal gain for one query. */
static datamunge_status rank_query(RankingScratch work, size_t count, double* ideal) {
  DATAMUNGE_TRY(order_row(work.labels, count, work.order, work.ideal));
  DATAMUNGE_TRY(order_row(work.scores, count, work.order, work.predicted));
  for (size_t j = 0; j < count; ++j) {
    const double label = work.labels[j];
    const double gain  = exp2(label) - 1.0;
    if (label < 0 || !isfinite(gain))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid ranking relevance grade");
    work.gain[j]                 = gain;
    work.rank[work.predicted[j]] = j;
  }
  *ideal = datamunge_nn_ranking_dcg(work.gain, work.ideal, work.discount, count);
  if (!isfinite(*ideal))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ranking gain sum overflow");
  return DATAMUNGE_OK;
}

/** @brief Fill the pairwise weights for a ranked query in document order. */
static void
fill_weights(RankingScratch work, size_t count, double ideal, bool lambda, double* output) {
  for (size_t i = 0; i < count; ++i)
    for (size_t j = 0; j < count; ++j) {
      double value = 0.;
      if (work.labels[i] > work.labels[j] && ideal > 0)
        value = lambda ? ((work.gain[i] - work.gain[j]) / ideal) *
                             fabs(work.discount[work.rank[i]] - work.discount[work.rank[j]])
                       : 1.;
      *output++ = value;
    }
}

datamunge_status datamunge_nn_ranking_weights(
    datamunge_nn_RankingMatrix scores,
    datamunge_nn_RankingMatrix grades,
    bool                       lambda,
    double*                    mean_ndcg,
    double**                   weights) {
  const datamunge_nn_FormulaLayout x = {
      {scores.layout.shape, scores.layout.rank}, scores.layout.dtype};
  const datamunge_nn_FormulaLayout y = {
      {grades.layout.shape, grades.layout.rank}, grades.layout.dtype};
  DATAMUNGE_TRY(datamunge_nn_ranking_validate(x, y));
  if (!mean_ndcg || !weights)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ranking: missing output");
  DATAMUNGE_TRY(check_storage(scores));
  DATAMUNGE_TRY(check_storage(grades));

  const int64_t rows = x.shape.dims[0], docs = x.shape.dims[1];
  const int64_t dimensions[] = {rows, docs, docs};
  int64_t       count;
  DATAMUNGE_TRY(datamunge_nn_shape_numel(dimensions, 3, &count));
  if ((uint64_t)count > SIZE_MAX / sizeof(double) ||
      (uint64_t)docs > SIZE_MAX / (4 * sizeof(double)) ||
      (uint64_t)docs > SIZE_MAX / (3 * sizeof(size_t)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "ranking: weight dimensions overflow");
  const size_t d     = (size_t)docs;
  double*      data  = datamunge_alloc(4 * d * sizeof *data);
  size_t*      ranks = datamunge_alloc(3 * d * sizeof *ranks);
  int64_t*     order = datamunge_alloc(d * sizeof *order);

  datamunge_status status = DATAMUNGE_OK;
  double*          result = NULL;
  double           total  = 0;
  int64_t          used   = 0;
  if (!data || !ranks || !order)
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "ranking: query workspace");
  else {
    const RankingScratch work = {
        data, data + d, data + 2 * d, data + 3 * d, ranks, ranks + d, ranks + 2 * d, order};
    for (size_t j = 0; j < d; ++j)
      work.discount[j] = 1.0 / log2((double)j + 2.);
    for (int64_t row = 0; row < rows; ++row) {
      read_row(grades, row, d, work.labels);
      read_row(scores, row, d, work.scores);
      double ideal = 0;
      status       = rank_query(work, d, &ideal);
      if (status != DATAMUNGE_OK)
        break;
      if (!result) {
        result = datamunge_alloc((size_t)count * sizeof *result);
        if (!result) {
          status = datamunge_error(DATAMUNGE_NO_MEMORY, "ranking: weight storage");
          break;
        }
      }
      if (ideal > 0) {
        total += datamunge_nn_ranking_dcg(work.gain, work.predicted, work.discount, d) / ideal;
        ++used;
      }
      fill_weights(work, d, ideal, lambda, result + (size_t)row * d * d);
    }
  }
  datamunge_free(order);
  datamunge_free(ranks);
  datamunge_free(data);
  if (status == DATAMUNGE_OK) {
    *mean_ndcg = used ? total / (double)used : 0.;
    *weights   = result;
  } else
    datamunge_free(result);
  return status;
}

datamunge_status datamunge_nn_pairwise_ranking_loss(const datamunge_nn_FormulaBackend* backend) {
  DATAMUNGE_TRY(datamunge_nn_formula_check_backend(backend));
  datamunge_nn_FormulaLayout scores, weights;
  DATAMUNGE_TRY(backend->layout(backend->user, SCORES, &scores));
  DATAMUNGE_TRY(backend->layout(backend->user, TARGET, &weights));
  if (!valid_matrix(scores) || weights.dtype < 0 || weights.shape.rank != 3 ||
      !weights.shape.dims || weights.shape.dims[0] != scores.shape.dims[0] ||
      weights.shape.dims[1] != scores.shape.dims[1] ||
      weights.shape.dims[2] != scores.shape.dims[1])
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid pairwise ranking geometry");
  const datamunge_nn_FormulaStep steps[] = {
      {DATAMUNGE_NN_FORMULA_EXPAND_LAST, RESULT, SCORES, SCORES, 0},
      {DATAMUNGE_NN_FORMULA_EXPAND_AXIS_ONE, TEMP, SCORES, SCORES, 0},
      {DATAMUNGE_NN_FORMULA_SUBTRACT, RESULT, RESULT, TEMP, 0},
      {DATAMUNGE_NN_FORMULA_DETACH, TEMP, TARGET, TARGET, 0},
      {DATAMUNGE_NN_FORMULA_NEGATE, RESULT, RESULT, RESULT, 0},
      {DATAMUNGE_NN_FORMULA_SOFTPLUS, RESULT, RESULT, RESULT, 0},
      {DATAMUNGE_NN_FORMULA_MULTIPLY, RESULT, TEMP, RESULT, 0},
      {DATAMUNGE_NN_FORMULA_SUM_LAST_TWO, RESULT, RESULT, RESULT, 0},
      {DATAMUNGE_NN_FORMULA_MEAN, RESULT, RESULT, RESULT, 0},
  };
  return datamunge_nn_formula_run(backend, steps, DATAMUNGE_NN_FORMULA_COUNT(steps));
}

datamunge_status datamunge_nn_listnet_loss(const datamunge_nn_FormulaBackend* backend) {
  DATAMUNGE_TRY(datamunge_nn_formula_check_backend(backend));
  datamunge_nn_FormulaLayout scores, grades;
  DATAMUNGE_TRY(backend->layout(backend->user, SCORES, &scores));
  DATAMUNGE_TRY(backend->layout(backend->user, TARGET, &grades));
  DATAMUNGE_TRY(datamunge_nn_ranking_validate(scores, grades));
  const datamunge_nn_FormulaStep steps[] = {
      {DATAMUNGE_NN_FORMULA_DETACH, TEMP, TARGET, TARGET, 0},
      {DATAMUNGE_NN_FORMULA_SOFTMAX, TEMP, TEMP, TEMP, 0},
      {DATAMUNGE_NN_FORMULA_LOG_SOFTMAX, RESULT, SCORES, SCORES, 0},
      {DATAMUNGE_NN_FORMULA_MULTIPLY, RESULT, TEMP, RESULT, 0},
      {DATAMUNGE_NN_FORMULA_SUM_LAST, RESULT, RESULT, RESULT, 0},
      {DATAMUNGE_NN_FORMULA_MEAN, RESULT, RESULT, RESULT, 0},
      {DATAMUNGE_NN_FORMULA_NEGATE, RESULT, RESULT, RESULT, 0},
  };
  return datamunge_nn_formula_run(backend, steps, DATAMUNGE_NN_FORMULA_COUNT(steps));
}
