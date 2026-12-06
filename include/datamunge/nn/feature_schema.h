/** @file feature_schema.h
 *  @brief Validate and project a reserved constant feature. */
#ifndef DATAMUNGE_NN_FEATURE_SCHEMA_H
#define DATAMUNGE_NN_FEATURE_SCHEMA_H

#include <datamunge/nn/tensor.h>

DATAMUNGE_C_BEGIN

/** @brief One reserved matrix column and its required finite value. */
typedef struct datamunge_nn_ConstantFeature {
  int64_t column; /**< Zero-based feature column. */
  double  value;  /**< Value before conversion to matrix dtype. */
} datamunge_nn_ConstantFeature;

/** @brief One part of the projected feature matrix, in output order. */
typedef struct datamunge_nn_FeatureSlice {
  int64_t begin;    /**< Inclusive original column. */
  int64_t end;      /**< Exclusive original column. */
  bool    constant; /**< Fill this slice with the schema value. */
} datamunge_nn_FeatureSlice;

/** @brief The slices that form a projected matrix along its feature axis. */
typedef struct datamunge_nn_FeatureProjection {
  datamunge_nn_FeatureSlice slices[3]; /**< Nonempty runs of columns in output order. */
  size_t                    count;     /**< Number of populated slices. */
} datamunge_nn_FeatureProjection;

/** @brief Validate and initialize a constant feature.
 *  @param column Nonnegative reserved index.
 *  @param value Finite required value.
 *  @param out Receives the validated rule.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_ConstantFeature feature;
 *  datamunge_nn_constant_feature_init(1, 0.5, &feature);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_constant_feature_init(int64_t column, double value, datamunge_nn_ConstantFeature* out);

/** @brief Plan slices for projecting a floating matrix onto the feature rule.
 *  @param feature Reserved column rule.
 *  @param matrix Rank-two floating layout, with the reserved index in bounds.
 *  @param out Receives slices for the prefix, the reserved column and the suffix as applicable.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  const int64_t shape[] = {4, 3};
 *  datamunge_nn_TensorLayout matrix = {.shape = shape, .rank = 2, .dtype = DATAMUNGE_NN_FLOAT32};
 *  datamunge_nn_FeatureProjection projection;
 *  datamunge_nn_constant_feature_plan((datamunge_nn_ConstantFeature){1, 0.5}, matrix, &projection);
 *  // Three slices, with the middle slice filled with 0.5.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_constant_feature_plan(
    datamunge_nn_ConstantFeature    feature,
    datamunge_nn_TensorLayout       matrix,
    datamunge_nn_FeatureProjection* out);

/** @brief Find matching rows of a signed-stride CPU feature matrix.
 *  Compare against the rule value converted to the matrix dtype.
 *  @param feature Reserved column rule.
 *  @param storage CPU storage origin, with matrix.storage_bytes readable bytes.
 *                 Keep the storage unchanged until the call returns.
 *  @param matrix Geometry, signed element strides and dtype.
 *  @param out Receives increasing row indices, or NULL on success with no matches.
 *            Release the array with datamunge_free().
 *  @param count Receives the number of matching rows.
 *  @return DATAMUNGE_OK or a geometry, storage or workspace error.
 *  @par Example
 *  @code{.c}
 *  const float input[] = {1, 0, 2, 1};
 *  const int64_t shape[] = {2, 2};
 *  datamunge_nn_TensorLayout matrix = {shape, NULL, 2, 0, sizeof input, DATAMUNGE_NN_FLOAT32};
 *  int64_t* rows;
 *  size_t count;
 *  datamunge_nn_constant_feature_rows((datamunge_nn_ConstantFeature){1, 1}, input,
 *                                      matrix, &rows, &count); // count == 1, rows[0] == 1
 *  datamunge_free(rows);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_constant_feature_rows(
    datamunge_nn_ConstantFeature feature,
    const void*                  storage,
    datamunge_nn_TensorLayout    matrix,
    int64_t**                    out,
    size_t*                      count);

DATAMUNGE_C_END
#endif
