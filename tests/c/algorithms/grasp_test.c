/* C tests for datamunge/algorithms/grasp.h */
#include "../check.h"
#include <datamunge/algorithms/grasp.h>
#include <math.h>

int main(void) {
  /* square 0-1-2-3-0 with weights 1: max cut 4 (alternate sides) */
  const datamunge_algorithms_GraspNeighbor r0[2] = {{1, 1}, {3, 1}};
  const datamunge_algorithms_GraspNeighbor r1[2] = {{0, 1}, {2, 1}};
  const datamunge_algorithms_GraspNeighbor r2[2] = {{1, 1}, {3, 1}};
  const datamunge_algorithms_GraspNeighbor r3[2] = {{2, 1}, {0, 1}};
  const datamunge_algorithms_GraspNeighbor bad1[1] = {{0, 2}};
  const datamunge_algorithms_GraspNeighbor* rows[4] = {r0, r1, r2, r3};
  const size_t sizes[4] = {2, 2, 2, 2};
  const int alt[4] = {0, 1, 0, 1};
  const int same[4] = {0, 0, 0, 0};
  datamunge_algorithms_GraspOptions o = {0, 0, 0, 0};
  datamunge_algorithms_GraspRun r;
  datamunge_algorithms_GraspTrace t;
  datamunge_algorithms_GraspCutCheck c;
  datamunge_algorithms_GraspExactCut e;
  datamunge_algorithms_GraspDemoGraph demo;
  uint64_t s = datamunge_algorithms_grasp_rng_seed(0);
  size_t draw = 0, i, deg = 0;
  CHECK(s == 0x9E3779B97F4A7C15ULL);
  CHECK(datamunge_algorithms_grasp_rng_seed(5) == 5);
  s = 1;
  CHECK(datamunge_algorithms_grasp_rng_next(&s) == 0x40822041ULL && s == 0x40822041ULL);
  CHECK_STATUS(datamunge_algorithms_grasp_rng_below(&s, 0, &draw), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(s == 0x40822041ULL);
  CHECK_OK(datamunge_algorithms_grasp_max_cut_run(4, rows, sizes, 4, 5, .3, 1, o, &r));
  CHECK(r.value == 4 && r.n == 4 && r.side[0] != r.side[1] && r.side[0] == r.side[2]);
  CHECK(r.work.restarts == 5 && r.work.objective_calls == 5 && r.work.rng_words == 20);
  datamunge_algorithms_GraspRun_free(&r);
  CHECK_OK(datamunge_algorithms_grasp_max_cut_trace(4, rows, sizes, 4, 2, 0, 7, o, &t));
  CHECK(t.restart_count == 2 && t.construction_count == 8 && t.candidate_count == 2 * (4 + 3 + 2 + 1));
  CHECK(t.construction[1].candidate_offset == 4 && t.construction[1].candidate_count == 3);
  CHECK(t.restarts[1].best_value == 4 && t.final_sides[4] != t.final_sides[5]);
  CHECK(t.flip_count == 4 * t.run.work.local_passes && t.captured_entries == 2 * 9 + 2 * 14 + t.flip_count);
  datamunge_algorithms_GraspTrace_free(&t);
  o.max_trace_entries = 10;
  CHECK_STATUS(datamunge_algorithms_grasp_max_cut_trace(4, rows, sizes, 4, 2, 0, 7, o, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "GRASP trace-entry quota");
  o.max_trace_entries = 0;
  CHECK_STATUS(datamunge_algorithms_grasp_max_cut_run(4, rows, sizes, 3, 1, .3, 1, o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GRASP shape/iterations/alpha invalid");
  CHECK_STATUS(datamunge_algorithms_grasp_max_cut_run(4, rows, sizes, 4, 1, 1.5, 1, o, &r), DATAMUNGE_INVALID_ARGUMENT);
  rows[1] = bad1;
  {
    const size_t s1[4] = {2, 1, 2, 2};
    CHECK_STATUS(datamunge_algorithms_grasp_validate(4, rows, s1, 4, 1, .3, o), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "GRASP reciprocal weighted multiplicities differ");
  }
  rows[1] = r1;
  o.max_adjacency_entries = 7;
  CHECK_STATUS(datamunge_algorithms_grasp_validate(4, rows, sizes, 4, 1, .3, o), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "GRASP complete input cap");
  o.max_adjacency_entries = 0;
  CHECK_OK(datamunge_algorithms_grasp_cut_check(rows, sizes, 4, alt, 4, &c));
  CHECK(c.value == 4 && c.tolerance_local && c.n == 4 && c.flip_gains[0] == -2);
  datamunge_algorithms_GraspCutCheck_free(&c);
  CHECK_OK(datamunge_algorithms_grasp_cut_check(rows, sizes, 4, same, 4, &c));
  CHECK(c.value == 0 && !c.tolerance_local && c.flip_gains[3] == 2);
  datamunge_algorithms_GraspCutCheck_free(&c);
  CHECK_STATUS(datamunge_algorithms_grasp_cut_check(rows, sizes, 4, same, 3, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MAX-CUT side shape");
  CHECK_OK(datamunge_algorithms_grasp_exact_max_cut(rows, sizes, 4, 0, &e));
  CHECK(e.value == 4 && e.partitions == 8 && e.side[0] == 0 && e.side[1] == 1);
  datamunge_algorithms_GraspExactCut_free(&e);
  CHECK_STATUS(datamunge_algorithms_grasp_exact_max_cut(rows, sizes, 4, 7, &e), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "exact MAX-CUT partition cap");
  CHECK_OK(datamunge_algorithms_grasp_exact_max_cut(rows, sizes, 0, 0, &e));
  CHECK(e.partitions == 1 && e.value == 0);
  datamunge_algorithms_GraspExactCut_free(&e);
  datamunge_algorithms_grasp_demo_graph(&demo);
  for (i = 0; i < 14; ++i) deg += demo.row_sizes[i];
  CHECK(deg % 2 == 0 && deg > 0);
  {
    const datamunge_algorithms_GraspNeighbor* drows[14];
    for (i = 0; i < 14; ++i) drows[i] = demo.rows[i];
    CHECK_OK(datamunge_algorithms_grasp_validate(14, drows, demo.row_sizes, 14, 1, .3, o));
  }
  return check_finish();
}
