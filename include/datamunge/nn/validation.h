/** @file validation.h
 *  @brief Balanced folds and sample-weighted cross-validation (C++: validation.hpp).
 */
#ifndef DATAMUNGE_NN_VALIDATION_H
#define DATAMUNGE_NN_VALIDATION_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed complementary training and validation row positions.
 *  @par Example
 *  @code
 *  const size_t train[] = {2, 3}, test[] = {0, 1};
 *  datamunge_nn_Fold fold = {datamunge_cvec_sz_of(train, 2), datamunge_cvec_sz_of(test, 2)};
 *  @endcode
 *  @see datamunge_nn_kfold */
typedef struct datamunge_nn_Fold {
  datamunge_cvec_sz training;   /**< Fitting rows in ascending order for generated folds. */
  datamunge_cvec_sz validation; /**< Held-out rows in prediction order. */
} datamunge_nn_Fold;

/** @brief Owned partition list with zero-based indices.
 *  @par Example
 *  @code
 *  datamunge_nn_Folds folds = {0};
 *  datamunge_nn_Folds_clear(&folds);
 *  @endcode
 *  @see datamunge_nn_Folds_clear */
typedef struct datamunge_nn_Folds {
  size_t size;               /**< Number of partition views. */
  datamunge_nn_Fold* data;   /**< Partition views valid until cleared. */
  size_t* indices;           /**< Storage backing the views; released by clear. */
} datamunge_nn_Folds;

/** @brief Permutes a contiguous sequence in place without changing its membership.
 *  @param indices Borrowed sequence, valid during the callback.
 *  @param size Number of row indices.
 *  @param context Caller state, which can hold an alternate standard-library generator.
 *  @return DATAMUNGE_OK or a callback status propagated unchanged.
 *  @see datamunge_nn_stratified_kfold */
typedef datamunge_status (*datamunge_nn_FoldShuffle)(size_t* indices, size_t size, void* context);

/** @brief Clears a zero-initialized or owned partition list.
 *  @param folds List to release and reset, or NULL.
 *  @par Example
 *  @code
 *  datamunge_nn_Folds folds = {0};
 *  datamunge_nn_Folds_clear(&folds);
 *  @endcode
 *  @see datamunge_nn_kfold */
DATAMUNGE_C_API void datamunge_nn_Folds_clear(datamunge_nn_Folds* folds);

/** @brief Builds ascending training complements for exact held-out coverage.
 *  @param rows Number of source rows.
 *  @param validation Borrowed strided validation lists in fold order.
 *  @param count Number of lists; zero is valid only with zero source rows.
 *  @param out Empty or uninitialized output; cleared on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid partitions or
 *  coverage, or DATAMUNGE_NO_MEMORY for allocation failure or unrepresentable sizes.
 *  @par Example
 *  @code
 *  const size_t a[] = {1, 0}, b[] = {2, 3};
 *  const datamunge_cvec_sz validation[] = {datamunge_cvec_sz_of(a, 2), datamunge_cvec_sz_of(b, 2)};
 *  datamunge_nn_Folds folds = {0};
 *  datamunge_nn_complete_folds(4, validation, 2, &folds);
 *  datamunge_nn_Folds_clear(&folds);
 *  @endcode
 *  @see datamunge_nn_kfold */
DATAMUNGE_C_API datamunge_status datamunge_nn_complete_folds(size_t rows, const datamunge_cvec_sz* validation,
    size_t count, datamunge_nn_Folds* out);

/** @brief Splits rows into disjoint balanced folds, with the longer folds first.
 *  @param rows Number of source rows.
 *  @param k Fold count in [2, rows].
 *  @param seed MT19937-64 seed used by the default shuffle.
 *  @param shuffle Nonzero to permute rows before splitting.
 *  @param permute Optional alternate permutation callback, used only when shuffling.
 *  @param context Borrowed state for the alternate permutation.
 *  @param out Empty or uninitialized output; cleared on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY, or a callback status.
 *  @par Example
 *  @code
 *  datamunge_nn_Folds folds = {0};
 *  datamunge_nn_kfold(7, 3, 17, 0, NULL, NULL, &folds);
 *  datamunge_nn_Folds_clear(&folds);
 *  @endcode
 *  @par References
 *  - Hastie, Tibshirani and Friedman, The Elements of Statistical Learning, chapter 7,
 *    https://hastie.su.domains/ElemStatLearn/
 *  @see datamunge_nn_stratified_kfold */
DATAMUNGE_C_API datamunge_status datamunge_nn_kfold(size_t rows, int k, uint64_t seed, int shuffle,
    datamunge_nn_FoldShuffle permute, void* context, datamunge_nn_Folds* out);

/** @brief Shuffles classes in ascending label order and distributes rows round-robin.
 *  The round-robin starting position advances across classes to balance the full sample.
 *  @param labels Class IDs in source order; IDs need not be contiguous.
 *  @param rows Number of labels.
 *  @param k At least two folds and no more than the size of any class.
 *  @param seed MT19937-64 seed used by the default shuffle.
 *  @param permute Optional alternate permutation callback, called once per class.
 *  @param context Borrowed state for the alternate permutation.
 *  @param out Empty or uninitialized output; cleared on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY, or a callback status.
 *  @par Example
 *  @code
 *  const int labels[] = {-3, 7, -3, 7, -3, 7};
 *  datamunge_nn_Folds folds = {0};
 *  datamunge_nn_stratified_kfold(labels, 6, 3, 17, NULL, NULL, &folds);
 *  datamunge_nn_Folds_clear(&folds);
 *  @endcode
 *  @see datamunge_nn_kfold */
DATAMUNGE_C_API datamunge_status datamunge_nn_stratified_kfold(const int* labels, size_t rows, int k,
    uint64_t seed, datamunge_nn_FoldShuffle permute, void* context, datamunge_nn_Folds* out);

/** @brief Fits and scores one fold, returning a finite mean loss.
 *  @param fold Zero-based fold index.
 *  @param partition Borrowed training and validation indices for this invocation.
 *  @param mean Destination for the finite per-observation mean.
 *  @param context Caller state.
 *  @return DATAMUNGE_OK or a callback status propagated unchanged.
 *  @see datamunge_nn_cross_validate */
typedef datamunge_status (*datamunge_nn_FoldEvaluate)(size_t fold, datamunge_nn_Fold partition,
    double* mean, void* context);

/** @brief Calls the evaluator in fold order and weights each mean by its validation size.
 *  The caller must fit preprocessing and the model on training rows only.
 *  Index coverage is the caller's responsibility for manually supplied folds.
 *  @param folds Borrowed list of nonempty training and validation partitions.
 *  @param count Number of partitions.
 *  @param evaluate Required evaluator.
 *  @param context Borrowed evaluator state.
 *  @param losses Writable vector of count elements; entries may be written before an error.
 *  @param mean Receives the overall row-weighted loss on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for missing data or empty partitions,
 *  DATAMUNGE_RUNTIME_ERROR for nonfinite per-fold loss, DATAMUNGE_OVERFLOW for unrepresentable
 *  row counts, or a callback status.
 *  @par Example
 *  @code
 *  static datamunge_status evaluate(size_t fold, datamunge_nn_Fold rows, double* loss, void* context) {
 *    (void)rows;
 *    (void)context;
 *    *loss = (double)fold + 1;
 *    return DATAMUNGE_OK;
 *  }
 *  int main(void) {
 *    datamunge_nn_Folds folds = {0};
 *    double losses[3], mean;
 *    datamunge_status status = datamunge_nn_kfold(6, 3, 1, 0, NULL, NULL, &folds);
 *    if (status == DATAMUNGE_OK)
 *      status = datamunge_nn_cross_validate(folds.data, folds.size, evaluate, NULL,
 *          datamunge_vec_f64_of(losses, 3), &mean);
 *    datamunge_nn_Folds_clear(&folds);
 *    return status != DATAMUNGE_OK || mean != 2;
 *  }
 *  @endcode
 *  @see datamunge_nn_kfold */
DATAMUNGE_C_API datamunge_status datamunge_nn_cross_validate(const datamunge_nn_Fold* folds, size_t count,
    datamunge_nn_FoldEvaluate evaluate, void* context, datamunge_vec_f64 losses, double* mean);

DATAMUNGE_C_END
#endif /* DATAMUNGE_NN_VALIDATION_H */
