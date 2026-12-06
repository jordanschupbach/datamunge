/** @file feature_preprocessing_test.c
 *  @brief Native floating moments, standardization, intervals and exact-byte hashes. */
#include <datamunge/nn/detail/farmhash_fingerprint.h>
#include <datamunge/nn/feature_preprocessing.h>

#include "../check.h"
#include <float.h>

/** @brief Exercise both storage orders and a column with zero variance. */
static void check_moments(void) {
  const double row_major[] = {1, 7, 3, 7, 5, 7};
  const double feature_major[] = {1, 3, 5, 7, 7, 7};
  double means[2], scale[2], encoded[6];
  CHECK_OK(datamunge_nn_fit_feature_standardizer(row_major, DATAMUNGE_NN_FLOAT64, 3, 2, false, means, scale));
  CHECK(means[0] == 3 && means[1] == 7);
  CHECK_NEAR(scale[0], sqrt(8.0 / 3.0), 1e-15);
  CHECK(scale[1] == 1);
  double other_mean[2], other_scale[2];
  CHECK_OK(datamunge_nn_fit_feature_standardizer(
      feature_major, DATAMUNGE_NN_FLOAT64, 3, 2, true, other_mean, other_scale));
  CHECK(memcmp(means, other_mean, sizeof means) == 0 && memcmp(scale, other_scale, sizeof scale) == 0);
  CHECK_OK(datamunge_nn_standardize_features(row_major, DATAMUNGE_NN_FLOAT64, 3, 2, means, scale, encoded));
  for (size_t i = 0; i < 6; ++i) CHECK(encoded[i] == (row_major[i] - means[i % 2]) / scale[i % 2]);

  const float single[] = {0, 4, 2, 4};
  float fmean[2], fscale[2], values[4];
  CHECK_OK(datamunge_nn_fit_feature_standardizer(single, DATAMUNGE_NN_FLOAT32, 2, 2, false, fmean, fscale));
  CHECK(fmean[0] == 1 && fmean[1] == 4 && fscale[0] == 1 && fscale[1] == 1);
  CHECK_OK(datamunge_nn_standardize_features(single, DATAMUNGE_NN_FLOAT32, 2, 2, fmean, fscale, values));
  CHECK(values[0] == -1 && values[1] == 0 && values[2] == 1 && values[3] == 0);
  CHECK_OK(datamunge_nn_standardize_features(NULL, DATAMUNGE_NN_FLOAT32, 0, 2, NULL, NULL, NULL));
  CHECK_STATUS(datamunge_nn_fit_feature_standardizer(
                   (double[]){NAN}, DATAMUNGE_NN_FLOAT64, 1, 1, false, means, scale), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_fit_feature_standardizer(
                   (double[]){-DBL_MAX,DBL_MAX}, DATAMUNGE_NN_FLOAT64, 2, 1, false, means, scale), DATAMUNGE_OVERFLOW);
  CHECK_STATUS(datamunge_nn_fit_feature_standardizer(
                   row_major, DATAMUNGE_NN_FLOAT64, INT64_MAX, 3, false, means, scale), DATAMUNGE_OVERFLOW);
}

int main(void) {
  check_moments();
  const double values[] = {-2, -1, -0.0, 0.0, 1, 2, 3};
  const double edges[] = {-1, 0, 2};
  int64_t ids[7];
  CHECK_OK(datamunge_nn_feature_check_boundaries(edges, 3));
  CHECK_OK(datamunge_nn_bucketize_features(values, 7, edges, 3, ids));
  const int64_t expected[] = {0, 1, 2, 2, 2, 3, 3};
  CHECK(memcmp(ids, expected, sizeof ids) == 0);
  CHECK_OK(datamunge_nn_bucketize_features(values, 7, NULL, 0, ids));
  for (size_t i = 0; i < 7; ++i) CHECK(ids[i] == 0);
  CHECK_STATUS(datamunge_nn_feature_check_boundaries((double[]){-0.0, 0.0}, 2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_feature_check_boundaries((double[]){INFINITY}, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_bucketize_features((double[]){NAN}, 1, edges, 3, ids), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nonfinite bucket value");

  const datamunge_text words[] = {{NULL, 0}, {"a\0b", 3}, {"a", 1}, {"a\0b", 3}};
  CHECK_OK(datamunge_nn_hash_feature_buckets(words, 4, 113, ids));
  CHECK(ids[0] == (int64_t)(UINT64_C(11160318154034397263) % 113));
  CHECK(ids[1] == ids[3]);
  for (size_t i = 0; i < 4; ++i)
    CHECK(ids[i] == (int64_t)(datamunge_nn_farmhash_fingerprint64(words[i].data, words[i].size) % 113));
  CHECK_STATUS(datamunge_nn_hash_feature_buckets(words, 4, 0, ids), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
