/** @file transitive_closure_test.c
 *  @brief The C Warshall closure: reachability, counters, phases and error codes. */
#include <datamunge/algorithms/transitive_closure.h>
#include <stddef.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_ClosureOptions o = datamunge_algorithms_ClosureOptions_default();
  datamunge_algorithms_ClosureRun r;
  /* Path 0->1->2: 0 reaches 2, nothing reaches back. */
  const size_t path[] = {0, 1, 1, 2};
  CHECK_OK(datamunge_algorithms_transitive_closure_run(3, path, 2, 1, o, 0, &r));
  CHECK(r.n == 3 && r.reachable[0 * 3 + 2] == 1 && r.reachable[2 * 3 + 0] == 0);
  CHECK(r.reachable[1 * 3 + 1] == 1);
  CHECK(r.seeded_edges == 2 && r.row_tests == 9 && r.phases == NULL && r.phase_count == 0);
  CHECK(r.new_paths == 1);
  datamunge_algorithms_ClosureRun_free(&r);
  CHECK(r.reachable == NULL);

  /* Non-reflexive cycle still reaches itself; trace records n phases. */
  const size_t cyc[] = {0, 1, 1, 2, 2, 0};
  CHECK_OK(datamunge_algorithms_transitive_closure_run(3, cyc, 3, 0, o, 1, &r));
  int all = 1;
  for (size_t i = 0; i < 9; ++i) all &= r.reachable[i] == 1;
  CHECK(all);
  CHECK(r.phase_count == 3 && r.phases[2].intermediate == 2);
  CHECK(r.phases[2].candidate_updates == r.candidate_updates && r.phases[2].new_paths == r.new_paths);
  CHECK(r.phases[0].after[2 * 3 + 1] == 1); /* 2->0->1 after k=0 */
  datamunge_algorithms_ClosureRun_free(&r);

  /* Empty graph and NULL release. */
  CHECK_OK(datamunge_algorithms_transitive_closure_run(0, NULL, 0, 1, o, 1, &r));
  CHECK(r.n == 0 && r.reachable == NULL && r.phase_count == 0);
  datamunge_algorithms_ClosureRun_free(&r);
  datamunge_algorithms_ClosureRun_free(NULL);

  /* Errors. */
  const size_t bad[] = {0, 3};
  CHECK_STATUS(datamunge_algorithms_transitive_closure_run(3, bad, 1, 1, o, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "closure endpoint");
  CHECK_STATUS(datamunge_algorithms_transitive_closure_run(1001, NULL, 0, 1, o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "closure matrix");
  CHECK_STATUS(datamunge_algorithms_transitive_closure_run(200, NULL, 0, 1, o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "closure complete phase history");
  datamunge_algorithms_ClosureOptions few = o;
  few.max_updates = 2;
  CHECK_STATUS(datamunge_algorithms_transitive_closure_run(3, path, 2, 1, few, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "closure actual updates");
  return check_finish();
}
