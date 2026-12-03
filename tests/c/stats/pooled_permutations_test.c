/* C tests for the private src/datamunge/stats/pooled_permutations.h helpers. */
#include "../../../src/datamunge/stats/pooled_permutations.h"

#include "../check.h"

int main(void) {
  size_t count = 0;
  CHECK_OK(datamunge_stats_fixed_assignment_count(10, 3, 1000, &count));
  CHECK(count == 120);
  CHECK_OK(datamunge_stats_fixed_assignment_count(5, 0, 1, &count));
  CHECK(count == 1);
  CHECK_STATUS(datamunge_stats_fixed_assignment_count(10, 3, 119, &count), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "pooled permutation: exact assignment cap exceeded");
  CHECK_OK(datamunge_stats_fixed_assignment_count(60, 30, SIZE_MAX, &count));
  CHECK(count == 118264581564861424ULL);

  size_t group[2] = {0, 1};
  size_t visited = 1;
  while (datamunge_stats_next_fixed_assignment(group, 2, 5)) ++visited;
  CHECK(visited == 10 && group[0] == 3 && group[1] == 4);

  size_t order[6] = {0, 1, 2, 3, 4, 5};
  datamunge_random_SplitMix64 engine;
  datamunge_random_SplitMix64_seed(&engine, 3);
  datamunge_random_Source source = datamunge_random_SplitMix64_source(&engine);
  CHECK_OK(datamunge_stats_shuffle_assignment(order, 6, 3, &source));
  size_t seen = 0;
  for (size_t i = 0; i < 6; ++i) seen |= (size_t)1 << order[i];
  CHECK(seen == 63);
  return check_finish();
}
