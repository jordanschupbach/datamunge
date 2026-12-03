/* C tests for datamunge/algorithms/fisher_yates.h. */
#include <datamunge/algorithms/fisher_yates.h>

#include <stdint.h>

#include "../check.h"

int main(void) {
  const int items[5] = {10, 20, 30, 40, 50};
  datamunge_algorithms_ShuffleOutcome o;
  CHECK_OK(datamunge_algorithms_fisher_yates_shuffle_work(items, 5, 42, &o));
  CHECK(o.size == 5 && o.stages == 4 && o.random_words >= 4 && o.nontrivial_swaps <= 4);
  int sum = 0;
  for (size_t i = 0; i < o.size; ++i) sum += o.values[i];
  CHECK(sum == 150);
  datamunge_algorithms_ShuffleOutcome again;
  CHECK_OK(datamunge_algorithms_fisher_yates_shuffle_work(items, 5, 42, &again));
  CHECK(again.values[0] == o.values[0] && again.values[4] == o.values[4]);
  datamunge_algorithms_ShuffleOutcome_free(&again);

  datamunge_algorithms_ShuffleTrace t;
  CHECK_OK(datamunge_algorithms_fisher_yates_shuffle_trace(items, 5, 42, 0, &t));
  CHECK(t.step_count == 4 && t.steps[0].i == 4 && t.steps[3].i == 1 && t.input[2] == 30);
  CHECK(t.outcome.values[0] == o.values[0] && t.outcome.random_words == o.random_words);
  CHECK(t.steps[0].at_i == 50 && t.steps[0].j <= 4);
  datamunge_algorithms_ShuffleTrace_free(&t);
  datamunge_algorithms_ShuffleOutcome_free(&o);
  CHECK_STATUS(datamunge_algorithms_fisher_yates_shuffle_trace(items, 5, 42, 13, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "complete shuffle budget exceeded");

  /* choices (0,0,0,0): swap 4<->0, 3<->0, 2<->0, 1<->0. */
  const size_t choices[4] = {0, 0, 0, 0};
  int out[5];
  CHECK_OK(datamunge_algorithms_fisher_yates_from_choices(items, 5, choices, 4, out));
  CHECK(out[0] == 20 && out[1] == 30 && out[2] == 40 && out[3] == 50 && out[4] == 10);
  CHECK_STATUS(datamunge_algorithms_fisher_yates_from_choices(items, 5, choices, 3, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "shuffle choice count");
  const size_t bad[4] = {5, 0, 0, 0};
  CHECK_STATUS(datamunge_algorithms_fisher_yates_from_choices(items, 5, bad, 4, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "shuffle choice outside prefix");

  datamunge_algorithms_ShuffleCensus c;
  CHECK_OK(datamunge_algorithms_shuffle_choice_census(3, DATAMUNGE_ALGORITHMS_SHUFFLE_CENSUS_FISHER_YATES, 0, &c));
  CHECK(c.outcomes == 6 && c.work_units == 9 + 24 && c.permutation_count == 6);
  for (size_t k = 0; k < c.permutation_count; ++k) CHECK(c.permutation_counts[k] == 1);
  for (size_t p = 0; p < 9; ++p) CHECK(c.by_position[p] == 2);
  CHECK(c.permutations[0] == 0 && c.permutations[1] == 1 && c.permutations[2] == 2);
  datamunge_algorithms_ShuffleCensus_free(&c);
  CHECK_OK(datamunge_algorithms_shuffle_choice_census(3, DATAMUNGE_ALGORITHMS_SHUFFLE_CENSUS_ALL_POSITIONS, 0, &c));
  CHECK(c.outcomes == 27 && c.permutation_count == 6);
  datamunge_algorithms_ShuffleCensus_free(&c);
  CHECK_OK(datamunge_algorithms_shuffle_choice_census(3, DATAMUNGE_ALGORITHMS_SHUFFLE_CENSUS_CYCLIC_SHIFT, 0, &c));
  CHECK(c.outcomes == 3 && c.permutation_count == 3 && c.permutations[3] == 1 && c.permutations[5] == 0);
  datamunge_algorithms_ShuffleCensus_free(&c);
  CHECK_STATUS(datamunge_algorithms_shuffle_choice_census(3, 7, 0, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "unknown shuffle census rule");
  CHECK_STATUS(datamunge_algorithms_shuffle_choice_census(21, 0, 0, &c), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "shuffle choice count overflow");

  CHECK_OK(datamunge_algorithms_fisher_yates_seed_census(3, 0, 600, 0, &c));
  uint64_t total = 0;
  for (size_t k = 0; k < c.permutation_count; ++k) total += c.permutation_counts[k];
  CHECK(total == 600 && c.permutation_count == 6 && c.n == 3);
  datamunge_algorithms_ShuffleCensus_free(&c);
  CHECK_STATUS(datamunge_algorithms_fisher_yates_seed_census(3, UINT64_MAX, 2, 0, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "shuffle seed interval wraps");
  return check_finish();
}
