/* C tests for datamunge/algorithms/banker.h (the classic five-process, three-resource example). */
#include <datamunge/algorithms/banker.h>

#include "../check.h"

int main(void) {
  const int alloc[] = {0, 1, 0, 2, 0, 0, 3, 0, 2, 2, 1, 1, 0, 0, 2};
  const int maxd[] = {7, 5, 3, 3, 2, 2, 9, 0, 2, 2, 2, 2, 4, 3, 3};
  const int avail[] = {3, 3, 2};
  size_t seq[5];
  bool safe = false;
  CHECK_OK(datamunge_algorithms_banker_safety(alloc, maxd, avail, 5, 3, seq, &safe));
  CHECK(safe);
  CHECK(seq[0] == 1 && seq[1] == 3 && seq[2] == 4 && seq[3] == 0 && seq[4] == 2);
  bool ok = false;
  const int r1[] = {1, 0, 2};
  CHECK_OK(datamunge_algorithms_banker_request_grantable(1, r1, alloc, maxd, avail, 5, 3, &ok));
  CHECK(ok);
  const int r4[] = {3, 3, 0};
  CHECK_OK(datamunge_algorithms_banker_request_grantable(4, r4, alloc, maxd, avail, 5, 3, &ok));
  CHECK(!ok);
  CHECK_STATUS(datamunge_algorithms_banker_request_grantable(5, r1, alloc, maxd, avail, 5, 3, &ok), DATAMUNGE_OUT_OF_RANGE);
  uint64_t count = 0;
  CHECK_OK(datamunge_algorithms_banker_count_safe_sequences(alloc, maxd, avail, 5, 3, &count));
  CHECK(count >= 1);
  CHECK_STATUS(datamunge_algorithms_banker_count_safe_sequences(alloc, maxd, avail, 25, 3, &count),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "banker_count_safe_sequences: at most 24 processes");

  /* Two processes each waiting on the other's unit: both deadlocked. */
  const int a2[] = {1, 0, 0, 1};
  const int q2[] = {0, 1, 1, 0};
  const int none[] = {0, 0};
  size_t stuck[2], k = 9;
  CHECK_OK(datamunge_algorithms_deadlocked_processes(a2, q2, none, 2, 2, stuck, &k));
  CHECK(k == 2 && stuck[0] == 0 && stuck[1] == 1);
  const int one[] = {1, 0};
  CHECK_OK(datamunge_algorithms_deadlocked_processes(a2, q2, one, 2, 2, stuck, &k));
  CHECK(k == 0);

  /* The banker policy never deadlocks; claims are validated. */
  const int claim[] = {2, 2, 2, 2, 2, 2};
  const int total[] = {3, 3};
  datamunge_algorithms_AllocationRun run;
  CHECK_OK(datamunge_algorithms_simulate_resource_allocation(claim, total, 3, 2, DATAMUNGE_ALGORITHMS_ALLOCATION_BANKER,
                                                             2000, 1, &run));
  CHECK(!run.deadlocked && run.steps == 2000 && run.jobs_finished > 0);
  CHECK(run.utilisation > 0.0 && run.utilisation <= 1.0);
  const int big[] = {4, 0};
  CHECK_STATUS(datamunge_algorithms_simulate_resource_allocation(big, total, 1, 2, DATAMUNGE_ALGORITHMS_ALLOCATION_BANKER,
                                                                 10, 1, &run),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "simulate_resource_allocation: claim exceeds total");
  return check_finish();
}
