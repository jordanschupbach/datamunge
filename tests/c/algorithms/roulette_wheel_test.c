/** @file roulette_wheel_test.c
 *  @brief The C roulette-wheel selection: cumulative model, draws, traces, scaling and errors. */
#include <datamunge/algorithms/roulette_wheel.h>
#include <datamunge/algorithms/selection_rng.h>
#include <float.h>
#include <math.h>

#include "../check.h"

int main(void) {
  const double f[4] = {1, 0, 3, 4};
  datamunge_algorithms_RouletteRun r;
  CHECK_OK(datamunge_algorithms_roulette_wheel_run(f, 4, 2000, 1, datamunge_algorithms_RouletteOptions_default(), 1, &r));
  CHECK(r.population == 4 && r.picks_size == 2000 && r.draws_size == 2000);
  CHECK(r.cumulative[0] == 1 && r.cumulative[1] == 1 && r.cumulative[2] == 4 && r.cumulative[3] == 8);
  CHECK(r.total == 8 && !r.scaled);
  CHECK(r.counts[1] == 0); /* zero weight is never drawn */
  CHECK(r.counts[0] + r.counts[2] + r.counts[3] == 2000);
  CHECK(r.counts[3] > r.counts[0]);
  /* The first draw follows the selection stream. */
  datamunge_algorithms_SelRng rng = datamunge_algorithms_SelRng_init(1);
  const uint64_t w = datamunge_algorithms_SelRng_next(&rng);
  CHECK(r.draws[0].raw == w);
  CHECK(r.draws[0].target == r.draws[0].uniform * 8);
  int ok = 1;
  size_t comps = 0;
  for (size_t i = 0; i < r.draws_size; ++i) {
    ok &= r.draws[i].lower <= r.draws[i].target && r.draws[i].target < r.draws[i].upper;
    ok &= r.picks[i] == r.draws[i].index;
    comps += r.draws[i].comparisons;
  }
  CHECK(ok);
  CHECK(comps == r.comparisons);
  datamunge_algorithms_RouletteRun_free(&r);
  datamunge_algorithms_RouletteRun_free(NULL);

  /* Single entry: no comparisons. Overflowing sums scale by the maximum. */
  const double one[1] = {2};
  CHECK_OK(datamunge_algorithms_roulette_wheel_run(one, 1, 5, 0, datamunge_algorithms_RouletteOptions_default(), 0, &r));
  CHECK(r.comparisons == 0 && r.picks[4] == 0 && r.draws == NULL);
  datamunge_algorithms_RouletteRun_free(&r);
  const double big[2] = {DBL_MAX, DBL_MAX};
  CHECK_OK(datamunge_algorithms_roulette_wheel_run(big, 2, 3, 7, datamunge_algorithms_RouletteOptions_default(), 0, &r));
  CHECK(r.scaled && r.total == 2.0);
  datamunge_algorithms_RouletteRun_free(&r);

  /* Errors. */
  CHECK_STATUS(datamunge_algorithms_roulette_wheel_run(f, 0, 1, 1, datamunge_algorithms_RouletteOptions_default(), 0, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "roulette: empty model");
  const double bad[2] = {1, NAN};
  CHECK_STATUS(datamunge_algorithms_roulette_wheel_run(bad, 2, 1, 1, datamunge_algorithms_RouletteOptions_default(), 0, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "roulette: invalid fitness");
  const double zero[2] = {0, 0};
  CHECK_STATUS(datamunge_algorithms_roulette_wheel_run(zero, 2, 1, 1, datamunge_algorithms_RouletteOptions_default(), 0, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "roulette: zero model");
  datamunge_algorithms_RouletteOptions o = {0, 3, 0};
  CHECK_STATUS(datamunge_algorithms_roulette_wheel_run(f, 4, 4, 1, o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "roulette: complete policy");
  return check_finish();
}
