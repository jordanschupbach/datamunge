/* C tests for datamunge/algorithms/hopcroft_karp.h */
#include "../check.h"
#include <datamunge/algorithms/hopcroft_karp.h>

int main(void) {
  /* left 0-{0,1}, 1-{0}, 2-{1,2}: perfect matching of size 3 */
  const size_t edges[] = {0, 0, 0, 1, 1, 0, 2, 1, 2, 2};
  /* star: left 0, 1, 2 all adjacent only to right 0 */
  const size_t star[] = {0, 0, 1, 0, 2, 0};
  const size_t bad[] = {0, 3};
  datamunge_algorithms_HopcroftKarpOptions none = {0, 0, 0};
  datamunge_algorithms_HopcroftKarpOptions few = {0, 0, 3};
  datamunge_algorithms_HopcroftKarpRun r;
  datamunge_algorithms_HopcroftKarpTrace t;
  size_t i;
  CHECK_OK(datamunge_algorithms_hopcroft_karp_run(3, 3, edges, 5, none, &r));
  CHECK(r.size == 3 && r.n_left == 3 && r.n_right == 3);
  for (i = 0; i < 3; ++i) CHECK(r.match_right[r.match_left[i]] == i);
  CHECK(r.cover_left_count + r.cover_right_count == 3);
  CHECK(r.work.adjacency_edges == 5 && r.work.bfs_calls == r.augmenting_phases + 1);
  datamunge_algorithms_HopcroftKarpRun_free(&r);

  CHECK_OK(datamunge_algorithms_hopcroft_karp_run(3, 1, star, 3, none, &r));
  CHECK(r.size == 1 && r.match_left[0] == 0 && r.match_left[1] == DATAMUNGE_ALGORITHMS_BIPARTITE_UNMATCHED);
  CHECK(r.cover_left_count == 0 && r.cover_right_count == 1 && r.cover_right[0] == 0);
  datamunge_algorithms_HopcroftKarpRun_free(&r);

  CHECK_OK(datamunge_algorithms_hopcroft_karp_trace(3, 3, edges, 5, none, &t));
  CHECK(t.phase_count == t.run.work.bfs_calls && t.phases[0].bfs_index == 1 && t.phases[0].shortest_pairs == 1);
  CHECK(t.phases[t.phase_count - 1].shortest_pairs == 0);
  {
    size_t total = 0;
    for (i = 0; i < t.phase_count; ++i) total += t.phases[i].augmentation_count;
    CHECK(total == 3 && t.augmentation_count == 3);
  }
  CHECK(t.phase_distances[0] == 0 && t.augmentations[0].length == 1 && t.path_left[0] == 0 && t.path_right[0] == 0);
  datamunge_algorithms_HopcroftKarpTrace_free(&t);

  CHECK_OK(datamunge_algorithms_hopcroft_karp_run(0, 0, edges, 0, none, &r));
  CHECK(r.size == 0 && r.work.bfs_calls == 1);
  datamunge_algorithms_HopcroftKarpRun_free(&r);

  CHECK_STATUS(datamunge_algorithms_hopcroft_karp_trace(3, 3, edges, 5, few, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Hopcroft-Karp policy limit");
  CHECK(t.phases == NULL);
  CHECK_STATUS(datamunge_algorithms_hopcroft_karp_run(3, 3, bad, 1, none, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hopcroft_karp: edge endpoint out of range");
  return check_finish();
}
