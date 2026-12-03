/** @file perceptron_test.c
 *  @brief C tests for the perceptron (perceptron.h). */
#include <datamunge/algorithms/perceptron.h>
#include <math.h>

#include "../check.h"

int main(void) {
  const double a[] = {1.0}, b[] = {-1.0};
  const double* rows[] = {a, b};
  const size_t widths[] = {1, 1};
  const int labels[] = {1, -1};
  datamunge_algorithms_PerceptronModel m;
  /* Epoch 1: row 0 scores 0 -> update w=1,b=1; row 1 scores 0 -> update w=2,b=0. Epoch 2 clean. */
  CHECK_OK(datamunge_algorithms_perceptron_train(rows, widths, 2, labels, 2, 100, 1.0, &m));
  CHECK(m.dim == 1 && m.weights[0] == 2.0 && m.bias == 0.0);
  CHECK(m.converged && m.epochs_run == 2 && m.total_mistakes == 2);
  int label = 0;
  CHECK_OK(datamunge_algorithms_perceptron_predict(m.weights, m.dim, m.bias, a, 1, &label));
  CHECK(label == 1);
  CHECK_OK(datamunge_algorithms_perceptron_predict(m.weights, m.dim, m.bias, b, 1, &label));
  CHECK(label == -1);
  datamunge_algorithms_PerceptronModel_free(&m);
  CHECK(m.weights == NULL);

  datamunge_algorithms_PerceptronTrace t;
  CHECK_OK(datamunge_algorithms_perceptron_trace(rows, widths, 2, labels, 2, 1, 1.0, 0, &t));
  CHECK(t.visit_count == 2 && t.visits[0].updated && t.visits[0].score == 0.0 && t.visits[0].bias == 1.0);
  CHECK(t.visit_weights[0] == 1.0 && t.visit_weights[1] == 2.0 && t.visits[1].epoch == 1 && t.visits[1].row == 1);
  CHECK(!t.model.converged && t.model.epochs_run == 1);
  datamunge_algorithms_PerceptronTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_perceptron_trace(rows, widths, 2, labels, 2, 1, 1.0, 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "perceptron history cap");

  /* Zero score predicts -1; an empty model has no weights. */
  CHECK_OK(datamunge_algorithms_perceptron_predict(NULL, 0, 0.0, NULL, 0, &label));
  CHECK(label == -1);
  CHECK_OK(datamunge_algorithms_perceptron_train(NULL, NULL, 0, NULL, 0, 10, 1.0, &m));
  CHECK(m.dim == 0 && m.epochs_run == 0);

  const int bad[] = {1, 0};
  CHECK_STATUS(datamunge_algorithms_perceptron_train(rows, widths, 2, bad, 2, 1, 1.0, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "perceptron shape/label");
  CHECK_STATUS(datamunge_algorithms_perceptron_train(rows, widths, 2, labels, 1, 1, 1.0, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "perceptron shapes/rate");
  CHECK_STATUS(datamunge_algorithms_perceptron_train(rows, widths, 2, labels, 2, 1, 0.0, &m), DATAMUNGE_INVALID_ARGUMENT);
  const double nan[] = {NAN};
  const double* rn[] = {nan};
  CHECK_STATUS(datamunge_algorithms_perceptron_train(rn, widths, 1, labels, 1, 1, 1.0, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "perceptron nonfinite feature");
  const double huge[] = {1e308};
  const double* rh[] = {huge};
  CHECK_STATUS(datamunge_algorithms_perceptron_train(rh, widths, 1, labels, 1, 1, 10.0, &m), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "perceptron arithmetic overflow");
  CHECK_STATUS(datamunge_algorithms_perceptron_predict(a, 1, 0.0, a, 0, &label), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "perceptron prediction shape/bias");
  return check_finish();
}
