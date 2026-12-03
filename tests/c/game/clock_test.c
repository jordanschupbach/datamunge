/** @file clock_test.c
 *  @brief C tests for datamunge/game/clock.h. */
#include <datamunge/game/clock.h>

#include "../check.h"

int main(void) {
  datamunge_game_FixedClock clock;
  datamunge_game_TickBatch batch;

  CHECK_OK(datamunge_game_FixedClock_init(&clock, 0.01, 4));
  CHECK(clock.step == 0.01 && clock.max_steps == 4 && clock.remainder == 0);

  CHECK_OK(datamunge_game_FixedClock_advance(&clock, 0.025, &batch));
  CHECK(batch.steps == 2);
  CHECK_NEAR(batch.alpha, 0.5, 1e-9);
  CHECK(batch.dropped_seconds == 0);

  /* The carried half tick completes with the next half. */
  CHECK_OK(datamunge_game_FixedClock_advance(&clock, 0.005, &batch));
  CHECK(batch.steps == 1);
  CHECK(batch.alpha >= 0 && batch.alpha < 1e-9);

  /* Catch-up is bounded to max_steps; the excess is dropped. */
  datamunge_game_FixedClock_reset(&clock);
  CHECK(clock.remainder == 0);
  CHECK_OK(datamunge_game_FixedClock_advance(&clock, 1.0, &batch));
  CHECK(batch.steps == 4);
  CHECK_NEAR(batch.dropped_seconds, 0.96, 1e-12);
  CHECK(batch.alpha >= 0 && batch.alpha < 1);

  /* Errors leave the accumulator unchanged. */
  clock.remainder = 0.003;
  CHECK_STATUS(datamunge_game_FixedClock_advance(&clock, -1, &batch), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "elapsed seconds must be finite and nonnegative");
  CHECK_STATUS(datamunge_game_FixedClock_advance(&clock, NAN, &batch), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(clock.remainder == 0.003);

  CHECK_STATUS(datamunge_game_FixedClock_init(&clock, 0, 8), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid fixed clock configuration");
  CHECK_STATUS(datamunge_game_FixedClock_init(&clock, 2, 8), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_game_FixedClock_init(&clock, 0.01, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_game_FixedClock_init(&clock, 0.01, 10001), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_game_FixedClock_init(&clock, INFINITY, 8), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_game_FixedClock_init(&clock, 1e-6, 10000));
  CHECK_OK(datamunge_game_FixedClock_init(&clock, 1, 1));

  return check_finish();
}
