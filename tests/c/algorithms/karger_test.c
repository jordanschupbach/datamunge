/** @file karger_test.c
 *  @brief C tests for the seeded Karger minimum cut. */
#include <datamunge/algorithms/karger.h>
#include <stdint.h>
#include "../check.h"

int main(void) {
  /* two triangles joined by one bridge: min cut 1 */
  const datamunge_algorithms_KargerEdge e[] = {{0, 1}, {1, 2}, {2, 0}, {3, 4}, {4, 5}, {5, 3}, {2, 3}};
  datamunge_algorithms_MinCutResult r;
  CHECK_OK(datamunge_algorithms_karger_min_cut(6, e, 7, 0, 42, &r));
  CHECK(r.cut_size == 1 && r.side_a_size == 3 && r.side_b_size == 3);
  CHECK(r.side_a[0] == 0 && r.side_a[1] == 1 && r.side_a[2] == 2 && r.side_b[0] == 3);
  datamunge_algorithms_MinCutResult_free(&r);
  CHECK(r.side_a == NULL);

  datamunge_algorithms_KargerOptions o = {1000000, 1000000, 1000000};
  datamunge_algorithms_KargerTrace t;
  CHECK_OK(datamunge_algorithms_karger_trace(6, e, 7, 5, 7, o, &t));
  CHECK(t.trial_count == 5 && t.work.trials == 5 && t.effective_trials == 5 && t.seed == 7);
  CHECK(t.step_count == 20 && t.work.contractions == 20); /* 4 merges per connected trial */
  CHECK(t.trials[0].best_changed && t.trials[0].first_step == 0 && t.trials[0].step_count == 4);
  for (size_t i = 0; i < t.step_count; ++i) {
    CHECK(t.steps[i].groups_after + 1 == t.steps[i].groups_before);
    CHECK(t.steps[i].chosen_rank < t.steps[i].crossing_count);
    CHECK(t.step_labels[i * 6] == 0);
  }
  CHECK(t.trial_sides[0] == 0);
  CHECK(t.result.cut_size <= t.trials[0].cut_size);
  datamunge_algorithms_KargerTrace_free(&t);
  CHECK(t.steps == NULL && t.trials == NULL);

  /* disconnected: zero cut, no candidate edges */
  const datamunge_algorithms_KargerEdge loop[] = {{1, 1}};
  CHECK_OK(datamunge_algorithms_karger_min_cut(3, loop, 1, 2, 1, &r));
  CHECK(r.cut_size == 0 && r.side_a_size == 1 && r.side_b_size == 2);
  datamunge_algorithms_MinCutResult_free(&r);

  const datamunge_algorithms_KargerEdge bad[] = {{0, 3}};
  CHECK_STATUS(datamunge_algorithms_karger_min_cut(3, bad, 1, 1, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Karger endpoint");
  CHECK_STATUS(datamunge_algorithms_karger_min_cut(1, NULL, 0, 1, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Karger needs two vertices");
  o.max_trials = 4;
  CHECK_STATUS(datamunge_algorithms_karger_trace(6, e, 7, 5, 7, o, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Karger complete admission");
  o.max_trials = 0;
  o.max_history_records = 10;
  CHECK_STATUS(datamunge_algorithms_karger_trace(6, e, 7, 5, 7, o, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Karger complete history record");
  CHECK(t.steps == NULL && t.result.side_a == NULL);
  datamunge_algorithms_KargerTrace_free(NULL);
  datamunge_algorithms_MinCutResult_free(NULL);
  return check_finish();
}
