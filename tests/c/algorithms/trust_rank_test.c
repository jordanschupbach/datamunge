/** @file trust_rank_test.c
 *  @brief The C TrustRank: mass conservation, seed bias, histories and errors. */
#include <datamunge/algorithms/trust_rank.h>
#include <stddef.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_TrustRankWork w;
  /* 0 -> 1 -> 2 -> 0 cycle plus 3 -> 0; seed 0. */
  const size_t edges[] = {0, 1, 1, 2, 2, 0, 3, 0};
  const size_t seeds[] = {0};
  CHECK_OK(datamunge_algorithms_trust_rank_work(4, edges, 4, seeds, 1, 0.85, 1e-12, 1000, 5, &w));
  CHECK(w.converged && w.n == 4 && w.teleport[0] == 1.0 && w.teleport[3] == 0.0);
  double sum = 0;
  for (size_t i = 0; i < 4; ++i) sum += w.rank[i];
  CHECK_NEAR(sum, 1.0, 1e-12);
  CHECK(w.rank[3] == 0.0 && w.rank[0] > w.rank[1] && w.rank[1] > w.rank[2]);
  CHECK(w.iterate_count == 5 && w.iterates[0] == 1.0);
  CHECK(w.edge_visits == 4 * w.iterations && w.deltas[w.iterations - 1] < 1e-12);
  datamunge_algorithms_TrustRankWork_free(&w);
  CHECK(w.rank == NULL);

  /* Zero damping: the rank is the teleport vector after one update. */
  const size_t two[] = {1, 1};
  CHECK_OK(datamunge_algorithms_trust_rank_work(3, NULL, 0, two, 2, 0.0, 1e-9, 10, 0, &w));
  CHECK(w.rank[1] == 1.0 && w.iterations == 1 && w.iterate_count == 0 && w.converged);
  datamunge_algorithms_TrustRankWork_free(&w);
  datamunge_algorithms_TrustRankWork_free(NULL);

  CHECK_STATUS(datamunge_algorithms_trust_rank_work(0, NULL, 0, seeds, 1, 0.85, 1e-12, 10, 0, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "trust_rank: parameters");
  CHECK_STATUS(datamunge_algorithms_trust_rank_work(3, edges, 4, seeds, 1, 0.85, 1e-12, 10, 0, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "trust_rank: edge");
  const size_t bad_seed[] = {7};
  CHECK_STATUS(datamunge_algorithms_trust_rank_work(4, edges, 4, bad_seed, 1, 0.85, 1e-12, 10, 0, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "trust_rank: seed");
  CHECK_STATUS(datamunge_algorithms_trust_rank_work(4, edges, 4, seeds, 1, 0.85, 1e-12, 10, 250001, &w), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "trust_rank: budget");
  return check_finish();
}
