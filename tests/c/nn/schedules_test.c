#include <datamunge/nn/schedules.h>

#include "../check.h"

int main(void) {
  double rate = -1.0;
  CHECK_OK(datamunge_nn_schedule_step_decay(1.0, 0.5, 10, 20, &rate));
  CHECK(rate == 0.25);
  CHECK_OK(datamunge_nn_schedule_step_decay(1.0, 0.5, 10, 19, &rate));
  CHECK(rate == 0.5);
  CHECK_OK(datamunge_nn_schedule_exponential(1.0, 0.25, 10, 5, &rate));
  CHECK(rate == 0.5);
  CHECK_OK(datamunge_nn_schedule_cosine(1.0, 0.0, 10, 10, &rate));
  CHECK(rate == 0.0);
  CHECK_OK(datamunge_nn_schedule_cosine(1.0, 0.0, 10, INT64_MAX, &rate));
  CHECK(rate == 0.0);
  CHECK_OK(datamunge_nn_schedule_warmup(1.0, 10, 5, &rate));
  CHECK(rate == 0.5);
  CHECK_OK(datamunge_nn_schedule_warmup(1.0, 0, 0, &rate));
  CHECK(rate == 1.0);
  CHECK_OK(datamunge_nn_schedule_warmup_cosine(1.0, 0.0, 10, 30, 10, &rate));
  CHECK(rate == 1.0);
  CHECK_OK(datamunge_nn_schedule_warmup_cosine(1.0, 0.0, 0, 30, 30, &rate));
  CHECK(rate == 0.0);
  CHECK_OK(datamunge_nn_schedule_one_cycle(0.25, 1.0, 0.0, 10, 30, 10, &rate));
  CHECK(rate == 1.0);
  CHECK_OK(datamunge_nn_schedule_one_cycle(0.25, 1.0, 0.0, 10, 30, 5, &rate));
  CHECK_NEAR(rate, 0.625, 1e-15);
  CHECK_OK(datamunge_nn_schedule_cyclical(0.0, 1.0, 10, 30, 0.5, &rate));
  CHECK(rate == 0.5);
  CHECK_OK(datamunge_nn_schedule_cyclical(0.0, 1.0, INT64_MAX / 2, INT64_MAX, 1.0, &rate));
  CHECK(rate == 0.0);

  rate = -3.0;
  CHECK_STATUS(datamunge_nn_schedule_step_decay(1, NAN, 10, 0, &rate), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "step decay needs factor in (0,1] and positive interval");
  CHECK_STATUS(
      datamunge_nn_schedule_exponential(INFINITY, 0.5, 10, 0, &rate), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_schedule_cosine(1, 0, 0, 0, &rate), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_schedule_warmup(1, -1, 0, &rate), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_schedule_warmup(1, 1, 0, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_schedule_warmup_cosine(1, 0, 10, 10, 0, &rate), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_schedule_one_cycle(1, 0, 0, 10, 20, 0, &rate), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_schedule_cyclical(0, 1, INT64_MAX / 2 + 1, 0, 1, &rate),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(rate == -3.0);
  return check_finish();
}
