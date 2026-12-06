/** @file feature_preprocessing.h
 *  @brief Frozen feature moments, numeric buckets and categorical hashes. C++: feature_preprocessing.hpp. */
#ifndef DATAMUNGE_NN_FEATURE_PREPROCESSING_H
#define DATAMUNGE_NN_FEATURE_PREPROCESSING_H

#include <datamunge/base/text.h>
#include <datamunge/nn/dtype.h>

DATAMUNGE_C_BEGIN

/** @brief Fit per-column population means and standard deviations.
 *  A column whose population variance is zero receives a scale of one. All
 *  arrays are naturally aligned and disjoint, in Float32 or Float64.
 *  @param input Finite packed matrix with rows observations and columns features.
 *  @param dtype DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64.
 *  @param rows Positive number of observations.
 *  @param columns Positive number of features.
 *  @param feature_major True when each column is contiguous in input storage.
 *  @param mean Writable output of columns means, matching the input dtype.
 *  @param scale Writable output of columns standard deviations, matching the input dtype.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW, or a workspace or scheduler error.
 *  @par Example
 *  @code{.c}
 *  const double training[] = {1, 3, 3, 3};
 *  double means[2], scales[2];
 *  datamunge_nn_fit_feature_standardizer(training, DATAMUNGE_NN_FLOAT64, 2, 2, false, means, scales);
 *  @endcode
 *  @see datamunge_nn_standardize_features() */
DATAMUNGE_C_API datamunge_status datamunge_nn_fit_feature_standardizer(
    const void* input, int dtype, int64_t rows, int64_t columns, bool feature_major, void* mean, void* scale);

/** @brief Subtract the supplied column means and divide by their scales.
 *  @param input Packed row-major matrix of the given dtype.
 *  @param dtype DATAMUNGE_NN_FLOAT32 or DATAMUNGE_NN_FLOAT64.
 *  @param rows Number of observations, possibly zero.
 *  @param columns Number of features, possibly zero.
 *  @param mean Borrowed array of columns means, matching dtype.
 *  @param scale Borrowed array of columns scales, matching dtype.
 *  @param output Writable packed row-major output disjoint from the inputs.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  const float values[] = {1, 3}, mean[] = {2}, scale[] = {1};
 *  float result[2];
 *  datamunge_nn_standardize_features(values, DATAMUNGE_NN_FLOAT32, 2, 1, mean, scale, result);
 *  @endcode
 *  @see datamunge_nn_fit_feature_standardizer() */
DATAMUNGE_C_API datamunge_status datamunge_nn_standardize_features(
    const void* input, int dtype, int64_t rows, int64_t columns,
    const void* mean, const void* scale, void* output);

/** @brief Check that bucket boundaries are finite and strictly increasing.
 *  @param boundaries Borrowed array, possibly NULL when count is zero.
 *  @param count Number of boundaries.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  const double edges[] = {-2, 0, 2};
 *  datamunge_nn_feature_check_boundaries(edges, 3);
 *  @endcode
 *  @see datamunge_nn_bucketize_features() */
DATAMUNGE_C_API datamunge_status datamunge_nn_feature_check_boundaries(const double* boundaries, size_t count);

/** @brief Assign finite values to left-closed intervals.
 *  @param input Packed Float64 values.
 *  @param count Number of values.
 *  @param boundaries Finite strictly increasing edges, possibly empty.
 *  @param boundary_count Number of edges.
 *  @param out Writable packed Int64 IDs. A value at an edge goes in the higher bucket.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  const double values[] = {-1, 0, 1}, edges[] = {0};
 *  int64_t ids[3];
 *  datamunge_nn_bucketize_features(values, 3, edges, 1, ids);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_bucketize_features(
    const double* input, size_t count, const double* boundaries, size_t boundary_count, int64_t* out);

/** @brief Map byte strings to stable FarmHash Fingerprint64 buckets.
 *  @param values Borrowed strings, including any embedded NULs.
 *  @param count Number of strings.
 *  @param buckets Positive bucket count.
 *  @param out Writable packed Int64 bucket IDs.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  const datamunge_text values[] = {datamunge_text_of("oak"), datamunge_text_of("oak")};
 *  int64_t ids[2];
 *  datamunge_nn_hash_feature_buckets(values, 2, 8, ids);
 *  @endcode
 *  @see datamunge_nn_farmhash_fingerprint64() */
DATAMUNGE_C_API datamunge_status datamunge_nn_hash_feature_buckets(
    const datamunge_text* values, size_t count, int64_t buckets, int64_t* out);

DATAMUNGE_C_END
#endif
