/** @file nested_cross_validation.h
 *  @brief Fold-local model tuning and held-out regression scores (C++: nested_cross_validation.hpp).
 */
#ifndef DATAMUNGE_STATS_NESTED_CROSS_VALIDATION_H
#define DATAMUNGE_STATS_NESTED_CROSS_VALIDATION_H

#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>

DATAMUNGE_C_BEGIN

/** @brief Fits one candidate on training rows and predicts the held-out design.
 *  @param training Packed row-major training predictors, valid for the call.
 *  @param response Packed training outcomes in corresponding row order.
 *  @param query Packed row-major design to predict, without held-out outcomes.
 *  @param first Nonzero on the first candidate for this partition, including each outer refit.
 *  @param predictions Writable contiguous array of query.rows predictions, initially NaN.
 *  @param context Candidate state.
 *  @return DATAMUNGE_OK after writing every finite prediction, or a status to stop the fit.
 *  @see datamunge_stats_nested_cross_validate */
typedef datamunge_status (*datamunge_stats_NestedPredictor)(datamunge_cmat_f64 training, datamunge_cvec_f64 response,
    datamunge_cmat_f64 query, int first, datamunge_vec_f64 predictions, void* context);

/** @brief Evaluates the loss at one observation and prediction.
 *  @param observed Finite observed outcome.
 *  @param prediction Finite prediction for that row.
 *  @param loss Receives a finite loss, with smaller values preferred.
 *  @param context Caller state.
 *  @return DATAMUNGE_OK or a status to stop the fit.
 *  @see datamunge_stats_nested_cross_validate */
typedef datamunge_status (*datamunge_stats_NestedLoss)(double observed, double prediction, double* loss, void* context);

/** @brief Overrides the seeded permutation used to split a partition.
 *  @param rows Mutable array of row indices.
 *  @param size Length of the array.
 *  @param seed Outer seed or the next MT19937-64 word for an inner split.
 *  @param context Caller state.
 *  @return DATAMUNGE_OK after permuting the array, or a status to stop the fit.
 *  @see datamunge_stats_NestedCVOptions */
typedef datamunge_status (*datamunge_stats_NestedShuffle)(size_t* rows, size_t size, uint64_t seed, void* context);

/** @brief Retrieves the selected candidate's label after scoring an outer fold.
 *  @param context The selected candidate's borrowed state.
 *  @return Borrowed label copied immediately, which may be empty.
 *  @see datamunge_stats_NestedCandidate */
typedef datamunge_text (*datamunge_stats_NestedLabel)(void* context);

/** @brief One candidate setting and its fit-and-predict callback.
 *  @par Example
 *  @code
 *  datamunge_stats_NestedCandidate candidate = {0}; // supply predict before fitting
 *  @endcode
 *  @see datamunge_stats_nested_cross_validate */
typedef struct datamunge_stats_NestedCandidate {
  datamunge_stats_NestedPredictor predict; /**< Required callback. */
  void* context;                          /**< Borrowed state passed to predict. */
  datamunge_stats_NestedLabel label;       /**< Optional callback returning a fold's selected label. */
} datamunge_stats_NestedCandidate;

/** @brief Controls the balanced inner and outer partitions.
 *  @par Example
 *  @code
 *  datamunge_stats_NestedCVOptions options = {3, 2, 1, 0, NULL, NULL};
 *  @endcode
 *  @see datamunge_stats_nested_cross_validate */
typedef struct datamunge_stats_NestedCVOptions {
  int outer_folds;                          /**< Held-out fold count, at least two. */
  int inner_folds;                          /**< Tuning fold count within each outer training set, at least two. */
  uint64_t seed;                            /**< Reproducible seed for both levels. */
  int shuffle;                              /**< Nonzero to shuffle the splits. */
  datamunge_stats_NestedShuffle permute;     /**< Optional alternate seeded permutation. */
  void* shuffle_context;                    /**< Passed to the alternate permutation. */
} datamunge_stats_NestedCVOptions;

/** @brief Held-out rows and scores for one outer partition.
 *  @par Example
 *  @code
 *  datamunge_stats_NestedCVFold fold = {0};
 *  @endcode
 *  @see datamunge_stats_NestedCVResult */
typedef struct datamunge_stats_NestedCVFold {
  size_t size;           /**< Number of held-out rows. */
  size_t* test_rows;     /**< Original row indices in prediction order. */
  double* inner_loss;    /**< One row-weighted tuning loss per input candidate. */
  size_t selected_index; /**< Winning candidate index in input order. */
  char* selected_name;   /**< Owned NUL-terminated label, or NULL if empty. */
  size_t name_size;      /**< Number of label bytes, excluding the trailing terminator. */
  double test_loss;      /**< Mean held-out loss in this fold. */
} datamunge_stats_NestedCVFold;

/** @brief Owned predictions and the selected settings used to produce them.
 *  @par Example
 *  @code
 *  datamunge_stats_NestedCVResult result = {0};
 *  datamunge_stats_NestedCVResult_clear(&result);
 *  @endcode
 *  @see datamunge_stats_nested_cross_validate */
typedef struct datamunge_stats_NestedCVResult {
  size_t size;                          /**< Number of predictions. */
  double* predictions;                  /**< One held-out prediction per original row. */
  size_t fold_count;                     /**< Number of outer folds. */
  datamunge_stats_NestedCVFold* folds;   /**< Owned outer folds in split order. */
  double mean_loss;                      /**< Mean held-out loss weighted by individual rows. */
} datamunge_stats_NestedCVResult;

/** @brief Releases predictions, folds and their arrays, and zeroes the result.
 *  @param result Owned or zero-initialized result, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_NestedCVResult fit = {0};
 *  datamunge_stats_NestedCVResult_clear(&fit);
 *  @endcode
 *  @see datamunge_stats_nested_cross_validate */
DATAMUNGE_C_API void datamunge_stats_NestedCVResult_clear(datamunge_stats_NestedCVResult* result);

/** @brief Tunes on inner splits and refits each winner on the complete outer training partition.
 *  All candidates share the same inner partitions. Minimum mean loss wins, with ties broken by
 *  candidate order. Random row splitting assumes exchangeable observations.
 *  @param predictors Borrowed finite design matrix with at least one predictor.
 *  @param response Borrowed finite outcomes aligned with the design rows.
 *  @param candidates Borrowed array of candidate callbacks.
 *  @param count Number of candidates, at least one.
 *  @param options Split controls, or NULL for 5 outer folds, 4 inner folds, seed 1, and shuffling.
 *  @param loss Optional row-level loss; NULL selects squared error.
 *  @param loss_context State for the loss callback.
 *  @param out Empty or uninitialized owned output, zeroed on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for geometry or missing callbacks,
 *  DATAMUNGE_DOMAIN_ERROR for nonfinite predictions or losses, DATAMUNGE_NO_MEMORY for
 *  allocation failure, DATAMUNGE_LENGTH_ERROR for an unrepresentable label length, or a callback status.
 *  @par Example
 *  @code
 *  static datamunge_status predict(datamunge_cmat_f64 train, datamunge_cvec_f64 y,
 *      datamunge_cmat_f64 query, int first, datamunge_vec_f64 out, void* context) {
 *    (void)train; (void)query; (void)first; (void)context;
 *    for (size_t i = 0; i < out.size; ++i) out.data[i] = y.data[0];
 *    return DATAMUNGE_OK;
 *  }
 *  int main(void) {
 *    const double x[] = {1, 2, 3, 4, 5, 6}, y[] = {2, 2, 2, 2, 2, 2};
 *    const datamunge_stats_NestedCandidate candidate = {predict, NULL, NULL};
 *    const datamunge_stats_NestedCVOptions options = {3, 2, 1, 0, NULL, NULL};
 *    datamunge_stats_NestedCVResult fit = {0};
 *    const datamunge_status status = datamunge_stats_nested_cross_validate(
 *        datamunge_cmat_f64_of(x, 6, 1), datamunge_cvec_f64_of(y, 6), &candidate, 1, &options, NULL, NULL, &fit);
 *    const int failed = status != DATAMUNGE_OK || fit.mean_loss != 0;
 *    datamunge_stats_NestedCVResult_clear(&fit);
 *    return failed;
 *  }
 *  @endcode
 *  @par References
 *  Varma and Simon (2006), https://doi.org/10.1186/1471-2105-7-91
 *  @see datamunge_stats_NestedCVResult_clear */
DATAMUNGE_C_API datamunge_status datamunge_stats_nested_cross_validate(
    datamunge_cmat_f64 predictors, datamunge_cvec_f64 response, const datamunge_stats_NestedCandidate* candidates,
    size_t count, const datamunge_stats_NestedCVOptions* options, datamunge_stats_NestedLoss loss,
    void* loss_context, datamunge_stats_NestedCVResult* out);

DATAMUNGE_C_END
#endif /* DATAMUNGE_STATS_NESTED_CROSS_VALIDATION_H */
