/** @file rbf_network_test.c
 *  @brief C tests for the RBF network (rbf_network.h). */
#include <datamunge/algorithms/rbf_network.h>
#include <math.h>

#include "../check.h"

int main(void) {
  double input[61], target[61], grid[201], truth[201];
  CHECK_OK(datamunge_algorithms_rbf_example_data(11, input, target, grid, truth));
  CHECK(input[0] == 0.0 && grid[200] == 2 * 3.141592653589793 && truth[0] == 0.0);
  CHECK(fabs(target[10] - (sin(input[10]) + sin(3 * input[10]) / 3)) < 1.0);

  const double* rows[61];
  size_t widths[61];
  for (int i = 0; i < 61; ++i) {
    rows[i] = &input[i];
    widths[i] = 1;
  }
  const datamunge_algorithms_RBFTrainingOptions o = {1000000, 256, 1024, 1000, 10000000, 1000000, 1000000};
  datamunge_algorithms_RBFTrainingRun r;
  CHECK_OK(datamunge_algorithms_rbf_train(rows, widths, 61, target, 10, 1e-6, 0, 20, 0, &o, true, &r));
  CHECK(r.model.count == 10 && r.model.dimension == 1 && r.model.width > 0 && r.pass_count == 20);
  CHECK(r.design[0] == 1.0 && r.design[11] == 1.0 && r.initial_centers != NULL);
  CHECK(r.distance_tests == 20 * 61 * 10 + 45 + 61 * 10);
  size_t total = 0;
  for (size_t j = 0; j < 10; ++j) total += r.pass_counts[19 * 10 + j];
  CHECK(total == 61);

  /* Predictions track the noiseless curve. */
  const double* cs[10];
  size_t cw[10];
  for (size_t j = 0; j < 10; ++j) {
    cs[j] = r.model.centers + j;
    cw[j] = 1;
  }
  double err = 0;
  for (int i = 0; i <= 200; i += 10) {
    double p = 0;
    CHECK_OK(datamunge_algorithms_rbf_predict(cs, cw, 10, r.model.weights, 10, r.model.width, r.model.bias, &grid[i], 1, &p));
    err = fmax(err, fabs(p - truth[i]));
  }
  CHECK(err < 0.5);
  double p = 0;
  CHECK_STATUS(datamunge_algorithms_rbf_predict(cs, cw, 10, r.model.weights, 9, r.model.width, r.model.bias, grid, 1, &p),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RBF predict: model/input shape");

  /* Fixed-center readout matches the trained readout (which keeps the automatic width in long double). */
  datamunge_algorithms_RBFNetwork m;
  CHECK_OK(datamunge_algorithms_rbf_fit_output(rows, widths, 61, target, cs, cw, 10, r.model.width, 1e-6, &o, &m));
  CHECK_NEAR(m.bias, r.model.bias, 1e-6);
  CHECK_NEAR(m.weights[3], r.model.weights[3], 1e-6);
  datamunge_algorithms_RBFNetwork_free(&m);
  CHECK_STATUS(datamunge_algorithms_rbf_fit_output(rows, widths, 61, target, cs, cw, 10, 0, 1e-6, &o, &m),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RBF fixed output: positive width required");
  datamunge_algorithms_RBFTrainingRun_free(&r);

  /* Duplicate rows make zero-ridge readout singular. */
  const double one = 1;
  const double* dup[2] = {&one, &one};
  const size_t w1[2] = {1, 1};
  const double yy[2] = {0, 1};
  CHECK_STATUS(datamunge_algorithms_rbf_train(dup, w1, 2, yy, 2, 0, 1, 0, 0, &o, false, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "RBF: singular normal system");
  CHECK(r.model.centers == NULL);
  CHECK_STATUS(datamunge_algorithms_rbf_train(dup, w1, 2, yy, 2, -1, 1, 0, 0, &o, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  const size_t ragged[2] = {1, 2};
  CHECK_STATUS(datamunge_algorithms_rbf_train(dup, ragged, 2, yy, 2, 0, 1, 0, 0, &o, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RBF: row/target");
  return check_finish();
}
