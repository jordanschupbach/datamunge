/* C tests for algorithms/jump_search.h. */
#include <datamunge/algorithms/jump_search.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_JumpSearchSchedule s;
  CHECK_OK(datamunge_algorithms_jump_search_schedule(10, &s));
  CHECK(s.length == 10 && s.block_size == 3 && s.block_count == 4 && s.max_probes == 7);
  CHECK_OK(datamunge_algorithms_jump_search_schedule(16, &s));
  CHECK(s.block_size == 4 && s.block_count == 4);
  CHECK_OK(datamunge_algorithms_jump_search_schedule(0, &s));
  CHECK(s.length == 0 && s.block_size == 0 && s.block_count == 0 && s.max_probes == 0);
  CHECK_STATUS(datamunge_algorithms_jump_search_schedule((size_t)PTRDIFF_MAX + 1, &s), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "jump search signed length");

  const int a[] = {1, 3, 5, 7, 9, 11, 13, 15, 17, 19};
  datamunge_algorithms_JumpSearchAnalysis an;
  CHECK_OK(datamunge_algorithms_jump_search_analyze(a, 10, 13, &an));
  CHECK(an.result.found && an.result.index == 6 && an.result.probes == 4);
  CHECK(an.work.block_reads == 3 && an.work.scan_reads == 1 && an.work.greater_tests == 0);
  const int d[] = {2, 2, 2};
  CHECK_OK(datamunge_algorithms_jump_search_analyze(d, 3, 2, &an));
  CHECK(an.result.index == 0);
  CHECK_OK(datamunge_algorithms_jump_search_analyze(a, 10, 100, &an));
  CHECK(!an.result.found && an.result.index == -1 && an.work.block_reads == 4);

  datamunge_algorithms_JumpSearchTrace t;
  CHECK_OK(datamunge_algorithms_jump_search_trace(a, 10, 13, 0, &t));
  CHECK(t.probe_count == 4 && t.probes[2].index == 8 && t.probes[3].index == 6);
  CHECK(t.probes[2].action == DATAMUNGE_ALGORITHMS_JUMP_SEARCH_SELECT);
  CHECK(t.probes[3].action == DATAMUNGE_ALGORITHMS_JUMP_SEARCH_FOUND);
  datamunge_algorithms_JumpSearchTrace_free(&t);
  const int one[] = {1};
  CHECK_OK(datamunge_algorithms_jump_search_trace(one, 1, 1, 1000000, &t));
  CHECK(t.analysis.result.probes == 2 && t.probe_count == 2);
  datamunge_algorithms_JumpSearchTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_jump_search_trace(a, 10, 13, 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "jump search actual-record ceiling");
  CHECK_OK(datamunge_algorithms_jump_search_trace(NULL, 0, 0, 1, &t));
  CHECK(t.probe_count == 0);
  datamunge_algorithms_JumpSearchTrace_free(&t);
  datamunge_algorithms_JumpSearchTrace_free(NULL);
  return check_finish();
}
