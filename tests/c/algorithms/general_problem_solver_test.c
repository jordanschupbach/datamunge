/** @file general_problem_solver_test.c
 *  @brief C tests for datamunge/algorithms/general_problem_solver.h. */
#include <datamunge/algorithms/general_problem_solver.h>
#include <string.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_PlanningActions c;
  CHECK_OK(datamunge_algorithms_planning_binary_counter(3, &c));
  CHECK(c.count == 3 && c.actions[2].name.size == 7 && memcmp(c.actions[2].name.data, "carry-2", 7) == 0);
  CHECK(c.actions[2].require == 3 && c.actions[2].add == 4 && c.actions[2].remove == 3);

  /* Counting 0 -> 7 needs a plan that reaches all three bits. */
  datamunge_algorithms_PlanningRun r;
  CHECK_OK(datamunge_algorithms_general_problem_solver_run(0, 7, c.actions, 3, 32, &r));
  CHECK(r.found && r.final_state == 7 && r.action_count > 0 && r.work.visits > 0);
  datamunge_algorithms_PlanningCertificate cert;
  CHECK_OK(datamunge_algorithms_check_planning_plan(0, 7, c.actions, 3, r.action_indices, r.action_count, 0, &cert));
  CHECK(cert.applicable && cert.reaches_goals && cert.applied == r.action_count && cert.state_count == r.action_count + 1);
  datamunge_algorithms_PlanningCertificate_free(&cert);
  datamunge_algorithms_PlanningRun_free(&r);

  /* Too few steps: failure with cutoffs and an empty plan. */
  CHECK_OK(datamunge_algorithms_general_problem_solver_run(0, 4, c.actions, 3, 1, &r));
  CHECK(!r.found && r.action_count == 0 && r.final_state == 0 && r.work.depth_cutoffs > 0);
  datamunge_algorithms_PlanningRun_free(&r);

  datamunge_algorithms_PlanningTrace t;
  CHECK_OK(datamunge_algorithms_general_problem_solver_trace(0, 1, c.actions, 3, 4, 0, &t));
  CHECK(t.run.found && t.event_count == 6); /* visit, test, apply, visit, goal, finish */
  CHECK(t.events[2].kind == DATAMUNGE_ALGORITHMS_PLANNING_APPLY && t.events[2].next_state == 1);
  datamunge_algorithms_PlanningTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_general_problem_solver_trace(0, 7, c.actions, 3, 32, 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "planning: actual event cap or capacity");

  const char* name = NULL;
  CHECK_OK(datamunge_algorithms_planning_event_name(DATAMUNGE_ALGORITHMS_PLANNING_BACKTRACK, &name));
  CHECK(strcmp(name, "backtrack") == 0);
  CHECK_STATUS(datamunge_algorithms_planning_event_name((datamunge_algorithms_PlanningEventKind)42, &name),
               DATAMUNGE_INVALID_ARGUMENT);

  const size_t bad[1] = {3};
  CHECK_STATUS(datamunge_algorithms_check_planning_plan(0, 7, c.actions, 3, bad, 1, 0, &cert), DATAMUNGE_OUT_OF_RANGE);
  const size_t skip[1] = {1};
  CHECK_OK(datamunge_algorithms_check_planning_plan(0, 7, c.actions, 3, skip, 1, 0, &cert));
  CHECK(!cert.applicable && cert.applied == 0 && cert.state_count == 1);
  datamunge_algorithms_PlanningCertificate_free(&cert);
  CHECK_STATUS(datamunge_algorithms_planning_binary_counter(65, &c), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_algorithms_PlanningActions_free(&c);
  return check_finish();
}
