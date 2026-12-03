/** @file rounding_functions_test.c
 *  @brief The C rounding rules: halves, negatives, passthrough, sample summaries and errors. */
#include <datamunge/algorithms/rounding_functions.h>
#include <math.h>

#include "../check.h"

int main(void) {
  CHECK(datamunge_algorithms_round_half_to_even(2.5) == 2 && datamunge_algorithms_round_half_to_even(3.5) == 4);
  CHECK(datamunge_algorithms_round_half_to_even(-2.5) == -2 && datamunge_algorithms_round_half_to_even(-0.5) == 0);
  CHECK(datamunge_algorithms_round_half_away_from_zero(2.5) == 3 && datamunge_algorithms_round_half_away_from_zero(-2.5) == -3);
  CHECK(datamunge_algorithms_round_half_up(-2.5) == -2 && datamunge_algorithms_round_half_up(2.5) == 3);
  CHECK(datamunge_algorithms_round_half_down(2.5) == 2 && datamunge_algorithms_round_half_down(-2.5) == -3);
  CHECK(datamunge_algorithms_round_toward_zero(-2.7) == -2 && datamunge_algorithms_round_toward_zero(2.7) == 2);
  CHECK(datamunge_algorithms_round_half_to_even(0.49999999999999994) == 0);
  CHECK(datamunge_algorithms_round_half_to_even(-0.75) == -1);
  CHECK(signbit(datamunge_algorithms_round_half_up(-0.0)));
  CHECK(isnan(datamunge_algorithms_round_half_up(NAN)));
  CHECK(isinf(datamunge_algorithms_round_half_down(-INFINITY)));
  double r = 0;
  CHECK_OK(datamunge_algorithms_round_with(2.5, DATAMUNGE_ALGORITHMS_ROUND_CEIL, &r));
  CHECK(r == 3);
  CHECK_OK(datamunge_algorithms_round_with(-2.5, DATAMUNGE_ALGORITHMS_ROUND_FLOOR, &r));
  CHECK(r == -3);
  CHECK_STATUS(datamunge_algorithms_round_with(1, (datamunge_algorithms_RoundMode)7, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rounding: unsupported rule");
  const char* name = NULL;
  CHECK_OK(datamunge_algorithms_round_mode_name(DATAMUNGE_ALGORITHMS_ROUND_HALF_AWAY_FROM_ZERO, &name));
  CHECK_STR(name, "half-away-from-zero");
  CHECK_STATUS(datamunge_algorithms_round_mode_name((datamunge_algorithms_RoundMode)-1, &name), DATAMUNGE_INVALID_ARGUMENT);

  /* Ties 0.5..59.5: half-up has bias +0.5, half-to-even has zero bias. */
  double ties[60];
  datamunge_algorithms_rounding_example_ties(ties);
  CHECK(ties[0] == 0.5 && ties[59] == 59.5);
  datamunge_algorithms_RoundingRun run;
  CHECK_OK(datamunge_algorithms_rounding_run(ties, 60, DATAMUNGE_ALGORITHMS_ROUND_HALF_UP, 1000000, 1, &run));
  CHECK(run.size == 60 && run.ties == 60 && run.mean_error == 0.5 && run.steps_size == 60);
  CHECK(run.steps[0].tie && run.steps[0].fraction == 0.5L && run.steps[59].rounded == 60);
  datamunge_algorithms_RoundingRun_free(&run);
  datamunge_algorithms_RoundingRun_free(NULL);
  CHECK_OK(datamunge_algorithms_rounding_run(ties, 60, DATAMUNGE_ALGORITHMS_ROUND_HALF_TO_EVEN, 0, 0, &run));
  CHECK(run.mean_error == 0 && run.steps == NULL);
  datamunge_algorithms_RoundingRun_free(&run);
  CHECK_OK(datamunge_algorithms_rounding_run(NULL, 0, DATAMUNGE_ALGORITHMS_ROUND_FLOOR, 10, 1, &run));
  CHECK(run.size == 0 && run.mean_error == 0);
  datamunge_algorithms_RoundingRun_free(&run);

  CHECK_STATUS(datamunge_algorithms_rounding_run(ties, 60, DATAMUNGE_ALGORITHMS_ROUND_FLOOR, 59, 0, &run), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "rounding: sample policy");
  const double bad[2] = {1, NAN};
  CHECK_STATUS(datamunge_algorithms_rounding_run(bad, 2, DATAMUNGE_ALGORITHMS_ROUND_FLOOR, 0, 0, &run), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rounding: nonfinite sample");
  return check_finish();
}
