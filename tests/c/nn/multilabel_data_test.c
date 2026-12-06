/** @file multilabel_data_test.c
 *  @brief Native label validation, positive-class weights, frequency smoothing and empty rows. */
#include "../check.h"
#include <datamunge/nn/multilabel_data.h>
#include <math.h>

/** @brief Exercise integer and Boolean input, including absent classes and multi-category rows. */
static void check_summaries(void) {
  const int32_t labels[] = {1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0};
  float weights[3], prior[3];
  bool multiple = false;
  CHECK_OK(datamunge_nn_multilabel_summary(labels, DATAMUNGE_NN_INT32, 4, 3, weights, prior, &multiple));
  CHECK(multiple);
  CHECK(weights[0] == 1.0f && weights[1] == 2.0f && weights[2] == 2.0f);
  CHECK(prior[0] == 0.5f && prior[1] == 2.0f / 6.0f && prior[2] == 2.0f / 6.0f);
  const uint8_t absent[32] = {0};
  CHECK_OK(datamunge_nn_multilabel_summary(absent, DATAMUNGE_NN_BOOL, 32, 1, weights, prior, &multiple));
  CHECK(!multiple && weights[0] == 20.0f && prior[0] == 1.0f / 34.0f);
  CHECK_OK(datamunge_nn_multilabel_summary(NULL, DATAMUNGE_NN_FLOAT64, 0, 3, weights, prior, &multiple));
  for (size_t i = 0; i < 3; ++i) CHECK(weights[i] == 1.0f && prior[i] == 0.5f);
  CHECK(!multiple);
}

/** @brief Check that bad source values fail before touching requested summaries. */
static void check_bad_values(void) {
  const double invalid[] = {1., 0., NAN, 1.};
  float weights[] = {7.f, 7.f}, prior[] = {8.f, 8.f};
  bool multiple = true;
  CHECK_STATUS(datamunge_nn_multilabel_summary(invalid, DATAMUNGE_NN_FLOAT64, 2, 2,
      weights, prior, &multiple), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(weights[0] == 7.f && weights[1] == 7.f && prior[0] == 8.f && prior[1] == 8.f && multiple);
  CHECK_STATUS(datamunge_nn_multilabel_summary(invalid, DATAMUNGE_NN_FLOAT64, 2, 0,
      NULL, NULL, NULL), DATAMUNGE_INVALID_ARGUMENT);
  const float rgb[] = {0.0f, 1.0f, 0.25f, NAN};
  CHECK_OK(datamunge_nn_multilabel_validate_rgb(rgb, 3));
  CHECK_STATUS(datamunge_nn_multilabel_validate_rgb(rgb, 4), DATAMUNGE_INVALID_ARGUMENT);
}

int main(void) {
  check_summaries();
  check_bad_values();
  return check_finish();
}
