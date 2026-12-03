/** @file tournament_selection_test.c
 *  @brief C tests for datamunge/algorithms/tournament_selection.h. */
#include "../check.h"

#include <datamunge/algorithms/selection_rng.h>
#include <datamunge/algorithms/tournament_selection.h>

int main(void) {
  const double f[5] = {1.0, 5.0, 3.0, 5.0, -2.0};
  datamunge_algorithms_TournamentRun r;
  CHECK_OK(datamunge_algorithms_tournament_run(f, 5, 6, 3, 7, NULL, 1, &r));
  CHECK(r.pick_count == 6 && r.population == 5);
  CHECK(r.random_words == 18 && r.comparisons == 12 && r.step_count == 18);
  datamunge_algorithms_SelRng rng = datamunge_algorithms_SelRng_init(7);
  size_t total = 0, wins = 0;
  for (size_t i = 0; i < r.step_count; ++i) {
    const uint64_t raw = datamunge_algorithms_SelRng_next(&rng);
    CHECK(r.steps[i].raw_word == raw && r.steps[i].candidate == raw % 5);
    CHECK(f[r.steps[i].after] >= f[r.steps[i].candidate]);
  }
  for (size_t i = 0; i < 5; ++i) {
    total += r.contestant_counts[i];
    wins += r.counts[i];
  }
  CHECK(total == 18 && wins == 6);
  for (size_t s = 0; s < 6; ++s) CHECK(r.indices[s] == r.steps[s * 3 + 2].after);
  datamunge_algorithms_TournamentRun_free(&r);
  CHECK(r.indices == NULL);
  datamunge_algorithms_TournamentRun_free(NULL);

  /* k = 1 returns the drawn contestant itself. */
  CHECK_OK(datamunge_algorithms_tournament_run(f, 5, 3, 1, 0, NULL, 0, &r));
  rng = datamunge_algorithms_SelRng_init(0);
  for (size_t s = 0; s < 3; ++s) CHECK(r.indices[s] == datamunge_algorithms_SelRng_next(&rng) % 5);
  CHECK(r.comparisons == 0);
  datamunge_algorithms_TournamentRun_free(&r);

  CHECK_OK(datamunge_algorithms_tournament_run(NULL, 0, 0, 2, 1, NULL, 0, &r));
  CHECK(r.pick_count == 0);
  datamunge_algorithms_TournamentRun_free(&r);

  CHECK_STATUS(datamunge_algorithms_tournament_run(f, 5, 1, 0, 1, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tournament counts");
  const double bad[2] = {1.0, NAN};
  CHECK_STATUS(datamunge_algorithms_tournament_run(bad, 2, 1, 1, 1, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tournament finite fitness");
  CHECK_STATUS(datamunge_algorithms_tournament_run(NULL, 0, 1, 1, 1, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tournament empty population");
  datamunge_algorithms_TournamentOptions o = datamunge_algorithms_TournamentOptions_default();
  CHECK(o.max_contestants == 100000000);
  o.max_contestants = 5;
  CHECK_STATUS(datamunge_algorithms_tournament_run(f, 5, 2, 3, 1, &o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "tournament complete draws");
  o = datamunge_algorithms_TournamentOptions_default();
  o.max_records = 5;
  CHECK_STATUS(datamunge_algorithms_tournament_run(f, 5, 2, 3, 1, &o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "tournament capture geometry");
  o = datamunge_algorithms_TournamentOptions_default();
  o.max_population = 4;
  CHECK_STATUS(datamunge_algorithms_tournament_run(f, 5, 2, 3, 1, &o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "tournament geometry");
  return check_finish();
}
