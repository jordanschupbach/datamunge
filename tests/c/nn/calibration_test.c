/** @file calibration_test.c
 *  @brief Analytic inverse-temperature solutions, checked extents, and reliability bins. */
#include <datamunge/nn/calibration.h>
#include <datamunge/nn/parallel.h>

#include "../check.h"
#include <float.h>

/** @brief Exercise heap scratch and parallel row jobs with an analytic solution. */
static void test_parallel_fit(void) {
  enum { rows = 20000 };
  static double scores[rows * 2];
  static int64_t labels[rows];
  for (size_t r = 0; r < rows; ++r) {
    scores[2 * r] = 2.0;
    scores[2 * r + 1] = 0.0;
    labels[r] = r % 4 == 0 ? 1 : 0;
  }
  CHECK_OK(datamunge_nn_set_num_threads(8));
  double beta;
  CHECK_OK(datamunge_nn_fit_inverse_temperature(scores, labels, rows, 2, 4.0, &beta));
  CHECK_NEAR(beta, log(3.0) / 2.0, 1e-12);
  CHECK_OK(datamunge_nn_set_num_threads(1));
}

int main(void) {
  const double logits[] = {2, 0, 2, 0, 2, 0, 2, 0};
  const int64_t labels[] = {0, 0, 0, 1};
  const int64_t wrong[] = {1, 1, 1, 1};
  double beta;
  CHECK_OK(datamunge_nn_fit_inverse_temperature(logits, labels, 4, 2, 4.0, &beta));
  CHECK_NEAR(beta, log(3.0) / 2.0, 1e-12);
  CHECK_OK(datamunge_nn_fit_inverse_temperature(logits, labels, 4, 2, 0.1, &beta));
  CHECK(beta == 0.1);
  CHECK_OK(datamunge_nn_fit_inverse_temperature(logits, wrong, 4, 2, 4.0, &beta));
  CHECK(beta == 0.0);
  CHECK_OK(datamunge_nn_fit_inverse_temperature((double[]){7, 7}, labels, 1, 2, 4.0, &beta));
  CHECK(beta == 1.0);
  CHECK_OK(datamunge_nn_fit_inverse_temperature((double[]){7, 7}, labels, 1, 2, 0.25, &beta));
  CHECK(beta == 0.25);
  CHECK_STATUS(datamunge_nn_fit_inverse_temperature(logits, labels, INT64_MAX, 2, 4.0, &beta),
               DATAMUNGE_OVERFLOW);
  CHECK_STATUS(datamunge_nn_fit_inverse_temperature((double[]){-DBL_MAX, DBL_MAX}, labels, 1, 2, 4.0, &beta),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "temperature scaling centering overflowed");
  CHECK_STATUS(datamunge_nn_fit_inverse_temperature(
                   (double[]){0, -DBL_MAX, 0, -DBL_MAX, 0, -DBL_MAX},
                   (int64_t[]){1, 1, 1}, 3, 2, 4.0, &beta),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "temperature scaling derivative overflowed");
  CHECK_STATUS(datamunge_nn_fit_inverse_temperature((double[]){NAN, 0}, labels, 1, 2, 4.0, &beta),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_fit_inverse_temperature(logits, (int64_t[]){2}, 1, 2, 4.0, &beta),
               DATAMUNGE_INVALID_ARGUMENT);

  const double probabilities[] = {1, 0, 0.5, 0.5, 0.1, 0.9};
  const int64_t truth[] = {0, 1, 1};
  double bins[6], ece;
  int64_t predictions[3];
  CHECK_OK(datamunge_nn_top_label_reliability(probabilities, truth, 3, 2, 2, bins, predictions, &ece));
  CHECK(predictions[0] == 0 && predictions[1] == 0 && predictions[2] == 1);
  CHECK(bins[0] == 0.0 && bins[1] == 0.0 && bins[2] == 0.0 && bins[3] == 3.0);
  CHECK_NEAR(bins[4], 0.8, 1e-12);
  CHECK_NEAR(bins[5], 2.0 / 3.0, 1e-12);
  CHECK_NEAR(ece, 0.8 - 2.0 / 3.0, 1e-12);
  CHECK_STATUS(datamunge_nn_top_label_reliability((double[]){-0.01, 1.01}, truth, 1, 2, 2, bins, predictions, &ece),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "expected finite probabilities in [0,1]");
  CHECK_STATUS(datamunge_nn_top_label_reliability((double[]){0.2, 0.7}, truth, 1, 2, 2, bins, predictions, &ece),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "expected normalized probabilities and valid labels");
  CHECK_STATUS(datamunge_nn_top_label_reliability(probabilities, truth, 3, 2, INT64_MAX / 3,
                                                bins, predictions, &ece),
               DATAMUNGE_OVERFLOW);
  test_parallel_fit();
  return check_finish();
}
