#include <datamunge/algorithms/logitboost_study.h>
#include <datamunge/datasets/iris.h>

#include "../check.h"

static datamunge_status coordinate(void* context, double* out) {
  const double sequence[] = {1, -1, -3, .25, 3, -.5};
  size_t*      draws      = context;
  *out                    = sequence[(*draws)++ % 6];
  return DATAMUNGE_OK;
}

static datamunge_status abort_draw(void* context, double* out) {
  (void)context;
  (void)out;
  return DATAMUNGE_IO_ERROR;
}

int main(void) {
  datamunge_algorithms_LogitBoostData data  = {0};
  size_t                              draws = 0;
  CHECK_OK(datamunge_algorithms_logitboost_diagonal_data(3, coordinate, &draws, &data));
  CHECK(data.rows == 200 && draws == 600);
  CHECK(data.features[0] == -3 && data.features[1] == .25 && data.labels[0] == 0);
  CHECK(data.features[2] == 3 && data.features[3] == -.5 && data.labels[1] == 1);
  datamunge_algorithms_LogitBoostData_free(&data);
  CHECK_STATUS(
      datamunge_algorithms_logitboost_diagonal_data(3, abort_draw, NULL, &data),
      DATAMUNGE_IO_ERROR);
  CHECK(!data.features && !data.labels);
  CHECK_OK(datamunge_algorithms_logitboost_diagonal_data(3, NULL, NULL, &data));
  CHECK(data.rows == 271);
  for (size_t i = 0; i < data.rows; ++i) {
    const double sum = data.features[2 * i] + data.features[2 * i + 1];
    CHECK(fabs(sum) >= .3 && data.labels[i] == (sum > 0));
  }
  datamunge_algorithms_LogitBoostData_free(&data);

  datamunge_algorithms_LogitBoostIrisStudy study = {0};
  CHECK_OK(datamunge_algorithms_logitboost_iris_study(&study));
  CHECK(study.training.rows == 80 && study.testing.rows == 20 && study.model.round_count == 40);
  const datamunge_datasets_IrisData iris = datamunge_datasets_iris_data();
  for (size_t i = 0; i < study.testing.rows; ++i) {
    CHECK(study.testing.features[2 * i] == iris.petal_length[50 + i * 5]);
    CHECK(study.testing.features[2 * i + 1] == iris.petal_width[50 + i * 5]);
    CHECK(study.testing.labels[i] == (i >= 10));
    double probability = -1;
    CHECK_OK(datamunge_algorithms_logitboost_probability(
        &study.model, study.testing.features + 2 * i, 2, &probability));
    CHECK(study.probabilities[i] == probability && study.predictions[i] == (probability >= .5));
  }
  datamunge_algorithms_LogitBoostIrisStudy_free(&study);
  CHECK(
      !study.training.features && !study.model.stumps && !study.predictions &&
      !study.probabilities);
  return check_finish();
}
