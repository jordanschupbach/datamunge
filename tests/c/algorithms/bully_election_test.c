/* C tests for datamunge/algorithms/bully_election.h. */
#include "../check.h"

#include <datamunge/algorithms/bully_election.h>

int main(void) {
  /* Five processes, 4 down; 1 starts. */
  const char alive[] = {1, 1, 1, 1, 0};
  datamunge_algorithms_BullyResult r;
  CHECK_OK(datamunge_algorithms_bully_elect(5, alive, 5, 1, &r));
  CHECK(r.leader == 3);
  /* Phases: 1 -> {2,3,4} (2 answers), 3 -> {4} (none). */
  CHECK(r.election_messages == 4 && r.answer_messages == 2 && r.coordinator_messages == 3);
  CHECK_OK(datamunge_algorithms_bully_elect_fanout(5, alive, 5, 1, &r));
  CHECK(r.leader == 3 && r.election_messages == 6 && r.answer_messages == 3);

  CHECK_OK(datamunge_algorithms_bully_elect(3, "\0\0\0", 3, -1, &r));
  CHECK(r.leader == -1 && r.election_messages == 0);
  CHECK_STATUS(datamunge_algorithms_bully_elect(3, alive, 2, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bully liveness vector is shorter than process count");
  CHECK_STATUS(datamunge_algorithms_bully_elect(5, alive, 5, 4, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bully initiator must be a live in-range process");
  CHECK_STATUS(datamunge_algorithms_bully_elect(5, alive, 5, -1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bully election needs a live initiator when any process is up");

  datamunge_algorithms_BullyTrace t;
  datamunge_algorithms_BullyTraceOptions opt = {0, true};
  CHECK_OK(datamunge_algorithms_bully_elect_trace(5, alive, 5, 1, opt, &t));
  CHECK(t.result.leader == 3 && t.round_count == 2 && t.rounds[0].highest_responder == 3 && t.rounds[1].highest_responder == -1);
  CHECK(t.total_messages == 9 && t.message_count == 9 && t.delivered_messages == 7);
  CHECK(t.messages[0].kind == DATAMUNGE_ALGORITHMS_BULLY_ELECTION && t.messages[1].kind == DATAMUNGE_ALGORITHMS_BULLY_ANSWER);
  CHECK(t.messages[8].kind == DATAMUNGE_ALGORITHMS_BULLY_COORDINATOR && t.messages[8].phase == 2);
  CHECK(t.process_count == 5 && t.learned_leader[0] == 3 && t.learned_leader[3] == 3 && t.learned_leader[4] == -1);
  datamunge_algorithms_BullyTrace_free(&t);
  CHECK(t.messages == NULL);
  opt.record_messages = false;
  CHECK_OK(datamunge_algorithms_bully_elect_fanout_trace(5, alive, 5, 1, opt, &t));
  CHECK(t.fanout && t.message_count == 0 && t.total_messages == 12);
  datamunge_algorithms_BullyTrace_free(&t);
  opt.max_messages = 3;
  CHECK_STATUS(datamunge_algorithms_bully_elect_trace(5, alive, 5, 1, opt, &t), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "bully message budget exceeded");
  CHECK(t.rounds == NULL);
  return check_finish();
}
