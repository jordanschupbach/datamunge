/* C tests for datamunge/algorithms/zero_r.h. */
#include <datamunge/algorithms/zero_r.h>
#include <math.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_ZeroRModel m;
  const double y[4] = {2, -1, 2, -1};
  CHECK_OK(datamunge_algorithms_zero_r_train_column(y, NULL, 4, &m));
  CHECK(m.prediction == -1 && m.total == 4 && m.majority_count == 2);

  {
    datamunge_algorithms_ZeroRCounts c;
    CHECK_OK(datamunge_algorithms_zero_r_counts(y, NULL, 4, &c));
    CHECK(c.rows == 2 && c.class_values[0] == -1 && c.class_values[1] == 2);
    CHECK(c.count[1] == 2 && c.proportion[0] == 0.5);
    datamunge_algorithms_ZeroRCounts_free(&c);
    CHECK_OK(datamunge_algorithms_zero_r_counts(y, NULL, 0, &c));
    CHECK(c.rows == 0);
    datamunge_algorithms_ZeroRCounts_free(&c);
  }
  {
    const double train[3] = {0, 0, 1}, test[4] = {0, 1, 1, 1}, unseen[3] = {1, 2, 3};
    datamunge_algorithms_ZeroRConfusion c;
    datamunge_algorithms_ZeroREvaluation e;
    CHECK_OK(datamunge_algorithms_zero_r_train_column(train, NULL, 3, &m));
    CHECK_OK(datamunge_algorithms_zero_r_confusion(&m, test, NULL, 4, &c));
    CHECK(c.rows == 2 && c.predicted[0] == 4 && c.recall[0] == 1 && c.recall[1] == 0 && c.precision[0] == 0.25);
    datamunge_algorithms_ZeroRConfusion_free(&c);
    CHECK_OK(datamunge_algorithms_zero_r_evaluate(&m, test, NULL, 4, &e));
    CHECK(e.prediction == 0 && e.accuracy == 0.25 && e.balanced_accuracy == 0.5 && e.evaluated_rows == 4);
    CHECK_NEAR(e.training_accuracy, 2.0 / 3, 1e-15);
    CHECK_OK(datamunge_algorithms_zero_r_confusion(&m, unseen, NULL, 3, &c));
    CHECK(c.rows == 4 && c.class_values[0] == 0 && c.support[0] == 0 && c.recall[0] == 0);
    datamunge_algorithms_ZeroRConfusion_free(&c);
    CHECK_OK(datamunge_algorithms_zero_r_evaluate(&m, unseen, NULL, 3, &e));
    CHECK(e.observed_classes == 3 && e.accuracy == 0 && e.balanced_accuracy == 0);
    CHECK_STATUS(datamunge_algorithms_zero_r_evaluate(&m, test, NULL, 0, &e), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "zero_r_confusion: empty model or evaluation data");
  }
  {
    const double bad[4] = {0.5, INFINITY, NAN, 2147483648.0};
    const uint8_t mask[2] = {1, 0};
    const double ok[2] = {1, 1};
    int labels[2];
    for (int i = 0; i < 4; ++i) {
      CHECK_STATUS(datamunge_algorithms_zero_r_train_column(&bad[i], NULL, 1, &m), DATAMUNGE_INVALID_ARGUMENT);
      CHECK_STR(datamunge_last_error(), "ZeroR: expected finite integer labels in int range");
    }
    CHECK_STATUS(datamunge_algorithms_zero_r_labels(ok, mask, 2, labels), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "NullableColumn::at cannot access null value");
  }
  return check_finish();
}
