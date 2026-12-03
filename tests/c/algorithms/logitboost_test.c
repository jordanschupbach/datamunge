/* C tests for datamunge/algorithms/logitboost.h. */
#include "../check.h"

#include <datamunge/algorithms/logitboost.h>
#include <math.h>

int main(void) {
  /* One separable feature. */
  const double X[6] = {0, 1, 2, 10, 11, 12};
  const int y[6] = {0, 0, 0, 1, 1, 1};
  datamunge_algorithms_LogitBoostModel m;
  CHECK_OK(datamunge_algorithms_logitboost_train(X, 6, 1, y, 6, 5, 4.0, &m));
  CHECK(m.round_count == 5 && m.stumps[0].feature == 0 && m.stumps[0].threshold == 6.0);
  CHECK(m.log_likelihood[4] > m.log_likelihood[0] && m.log_likelihood[4] < 0);
  const double lo = 0.5, hi = 11.5;
  double p = 0;
  int c = -1;
  CHECK_OK(datamunge_algorithms_logitboost_probability(&m, &lo, 1, &p));
  CHECK(p < 0.1);
  CHECK_OK(datamunge_algorithms_logitboost_predict(&m, &hi, 1, &c));
  CHECK(c == 1);
  const double bad = NAN;
  CHECK_STATUS(datamunge_algorithms_logitboost_predict(&m, &bad, 1, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "logitboost: nonfinite query");
  datamunge_algorithms_LogitBoostModel_free(&m);

  datamunge_algorithms_LogitBoostTrace t;
  CHECK_OK(datamunge_algorithms_logitboost_trace(X, 6, 1, y, 6, 3, 4.0, 0, &t));
  CHECK(t.round_count == 3 && t.n == 6 && t.rounds[0].weights[0] == 0.25 && t.rounds[0].responses[0] == -2.0);
  CHECK(t.rounds[2].log_likelihood == t.model.log_likelihood[2]);
  datamunge_algorithms_LogitBoostTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_logitboost_trace(X, 6, 1, y, 6, 3, 4.0, 3 * 19 - 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "logitboost: trace quota");

  CHECK_STATUS(datamunge_algorithms_logitboost_train(X, 6, 1, y, 5, 1, 4.0, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "logitboost: size mismatch");
  CHECK_STATUS(datamunge_algorithms_logitboost_train(X, 6, 1, y, 6, 1, 0.0, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(m.stumps == NULL);
  CHECK_OK(datamunge_algorithms_logitboost_train(NULL, 0, 0, NULL, 0, 4, 4.0, &m));
  CHECK(m.round_count == 0);
  datamunge_algorithms_LogitBoostModel_free(&m);

  datamunge_algorithms_RegressionStump s;
  const double z[6] = {-1, -1, -1, 1, 1, 1}, w[6] = {1, 1, 1, 1, 1, 1};
  CHECK_OK(datamunge_algorithms_fit_regression_stump(X, 6, 1, z, w, &s));
  CHECK(s.threshold == 6.0 && s.left_value == -1 && s.right_value == 1);
  return check_finish();
}
