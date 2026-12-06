/** @file feature_schema_test.c
 *  @brief Test native projection and CPU row selection for a constant feature. */

#include <datamunge/base/alloc.h>
#include <datamunge/nn/feature_schema.h>
#include <float.h>
#include <math.h>

#include "../check.h"

int main(void) {
  const int64_t                shape[] = {3, 2}, reverse_rows[] = {-2, 1};
  const float                  data[] = {0.1f, 0, 0.25f, 1, 0.1f, 2};
  datamunge_nn_TensorLayout    matrix = {shape, NULL, 2, 0, sizeof data, DATAMUNGE_NN_FLOAT32};
  datamunge_nn_ConstantFeature rule;
  CHECK(datamunge_nn_constant_feature_init(-1, 0.1, &rule) == DATAMUNGE_INVALID_ARGUMENT);
  CHECK(datamunge_nn_constant_feature_init(0, NAN, &rule) == DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_nn_constant_feature_init(0, 0.1, &rule));

  int64_t* rows  = NULL;
  size_t   count = 0;
  CHECK_OK(datamunge_nn_constant_feature_rows(rule, data, matrix, &rows, &count));
  CHECK(rows && count == 2 && rows[0] == 0 && rows[1] == 2);
  datamunge_free(rows);
  matrix.strides = reverse_rows;
  matrix.offset  = 4;
  rule           = (datamunge_nn_ConstantFeature){1, 2};
  CHECK_OK(datamunge_nn_constant_feature_rows(rule, data, matrix, &rows, &count));
  CHECK(rows && count == 1 && rows[0] == 0);
  datamunge_free(rows);
  rule.value = -1;
  CHECK_OK(datamunge_nn_constant_feature_rows(rule, data, matrix, &rows, &count));
  CHECK(count == 0 && rows == NULL);

  datamunge_nn_FeatureProjection projection;
  const int64_t                  wider[] = {3, 4}, empty[] = {0, 2};
  matrix.shape = wider;
  CHECK_OK(datamunge_nn_constant_feature_plan(rule, matrix, &projection));
  CHECK(projection.count == 3 && projection.slices[1].constant);
  CHECK(projection.slices[0].begin == 0 && projection.slices[2].end == 4);
  rule.column = 3;
  CHECK_OK(datamunge_nn_constant_feature_plan(rule, matrix, &projection));
  CHECK(projection.count == 2 && projection.slices[1].constant);
  rule.column  = 0;
  matrix.shape = empty;
  CHECK_OK(datamunge_nn_constant_feature_rows(rule, NULL, matrix, &rows, &count));
  CHECK(count == 0 && rows == NULL);

  const float   rounded[]    = {INFINITY, -INFINITY};
  const int64_t one_column[] = {2, 1};
  matrix =
      (datamunge_nn_TensorLayout){one_column, NULL, 2, 0, sizeof rounded, DATAMUNGE_NN_FLOAT32};
  rule.value = DBL_MAX;
  CHECK_OK(datamunge_nn_constant_feature_rows(rule, rounded, matrix, &rows, &count));
  CHECK(rows && count == 1 && rows[0] == 0);
  datamunge_free(rows);
  return check_finish();
}
