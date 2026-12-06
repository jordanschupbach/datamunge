/* C tests for datamunge/algorithms/adaboost.h. */
#include <datamunge/algorithms/adaboost.h>

#include "../check.h"

int main(void) {
  /* Separable 1-D data: one perfect stump at the midpoint 1.5, polarity -1. */
  const double x[] = {0.0, 1.0, 2.0, 3.0};
  const int y[] = {-1, -1, 1, 1};
  datamunge_algorithms_AdaBoostModel m;
  CHECK_OK(datamunge_algorithms_adaboost_train(x, 4, 1, y, 4, 50, &m));
  CHECK(m.rounds == 1);
  CHECK(m.stumps[0].feature == 0);
  CHECK(m.stumps[0].threshold == 1.5);
  CHECK(m.stumps[0].polarity == -1);
  CHECK(m.weak_error[0] == 0.0);
  CHECK(m.training_error[0] == 0.0);
  CHECK_NEAR(m.stumps[0].alpha, 0.5 * log((1.0 - 1e-12) / 1e-12), 1e-12);
  for (int i = 0; i < 4; ++i) {
    int p = 0;
    CHECK_OK(datamunge_algorithms_adaboost_predict(m.stumps, m.rounds, &x[i], 1, &p));
    CHECK(p == y[i]);
    CHECK(datamunge_algorithms_DecisionStump_classify(&m.stumps[0], &x[i]) == y[i]);
  }
  double margin = 0.0;
  CHECK_OK(datamunge_algorithms_adaboost_margin(m.stumps, m.rounds, &x[3], 1, &margin));
  CHECK(margin == m.stumps[0].alpha);
  CHECK_STATUS(datamunge_algorithms_adaboost_margin(m.stumps, m.rounds, x, 0, &margin), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "adaboost: feature index out of range");
  datamunge_algorithms_AdaBoostModel_free(&m);
  CHECK(m.stumps == NULL && m.rounds == 0);
  datamunge_algorithms_AdaBoostModel_free(NULL);

  /* Non-separable XOR-like data: weighted error stays below 1/2 only for a while; invariants. */
  const double xs[] = {0, 0, 0, 1, 1, 0, 1, 1, 2, 2};
  const int ys[] = {1, -1, -1, 1, 1};
  CHECK_OK(datamunge_algorithms_adaboost_train(xs, 5, 2, ys, 5, 20, &m));
  CHECK(m.rounds >= 1 && m.rounds <= 20);
  for (size_t t = 0; t < m.rounds; ++t) {
    CHECK(m.weak_error[t] < 0.5);
    CHECK(m.stumps[t].alpha > 0.0);
    CHECK(m.training_error[t] >= 0.0 && m.training_error[t] <= 1.0);
  }
  datamunge_algorithms_AdaBoostModel_free(&m);

  /* Single stump search: uniform weights on the separable data. */
  const double w[] = {0.25, 0.25, 0.25, 0.25};
  datamunge_algorithms_DecisionStump s;
  double err = -1.0;
  CHECK_OK(datamunge_algorithms_adaboost_train_stump(x, 4, 1, y, w, &s, &err));
  CHECK(err == 0.0 && s.threshold == 1.5 && s.polarity == -1);
  CHECK_OK(datamunge_algorithms_adaboost_train_stump(x, 4, 0, y, w, &s, &err));
  CHECK(isinf(err));

  /* Errors and empty input. */
  CHECK_STATUS(datamunge_algorithms_adaboost_train(x, 4, 1, y, 3, 5, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "adaboost: size mismatch");
  const double nan_predictor[] = {0, NAN, 2, 3};
  CHECK_STATUS(datamunge_algorithms_adaboost_train_stump(nan_predictor, 4, 1, y, w, &s, &err),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "adaboost: predictors must not contain NaN");
  CHECK_STATUS(datamunge_algorithms_adaboost_train(nan_predictor, 4, 1, y, 4, 5, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(m.stumps == NULL && m.rounds == 0);
  CHECK_OK(datamunge_algorithms_adaboost_train(NULL, 0, 3, NULL, 0, 5, &m));
  CHECK(m.rounds == 0 && m.stumps == NULL);
  return check_finish();
}
