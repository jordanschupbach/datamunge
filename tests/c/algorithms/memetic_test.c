/* C tests for datamunge/algorithms/memetic.h. */
#include "../check.h"

#include <datamunge/algorithms/memetic.h>
#include <math.h>

int main(void) {
  /* Square 0-1-2-3-0 with unit weights: max cut 4 (alternating sides). */
  const size_t off[5] = {0, 2, 4, 6, 8};
  const datamunge_algorithms_MemeticEdge e[8] = {{1, 1}, {3, 1}, {0, 1}, {2, 1}, {1, 1}, {3, 1}, {2, 1}, {0, 1}};
  datamunge_algorithms_MemeticGraph g = {4, (size_t*)off, (datamunge_algorithms_MemeticEdge*)e};

  datamunge_algorithms_MemeticMaxCutResult ex;
  CHECK_OK(datamunge_algorithms_memetic_max_cut_exact(4, &g, 24, &ex));
  CHECK(ex.value == 4 && ex.side_count == 4 && ex.side[0] == 0 && ex.side[1] == 1 && ex.side[2] == 0);
  datamunge_algorithms_MemeticMaxCutResult_free(&ex);

  datamunge_algorithms_MemeticAnalysis a;
  CHECK_OK(datamunge_algorithms_memetic_max_cut_analyze(4, &g, 6, 3, 1, 0, &a));
  CHECK(a.result.value == 4 && a.complete && a.initialized && a.generations_completed == 3 && a.locally_refined);
  CHECK(a.work.individuals == 6 + 3 * 5 && a.work.rng_draws > 0);
  datamunge_algorithms_MemeticAnalysis_free(&a);
  CHECK_OK(datamunge_algorithms_memetic_max_cut_analyze(4, &g, 6, 3, 1, 2, &a));
  CHECK(!a.complete && !a.initialized && a.work.local_checks == 2 && a.result.side_count == 4 && !a.locally_refined); /* the stopped candidate is still evaluated */
  datamunge_algorithms_MemeticAnalysis_free(&a);

  datamunge_algorithms_MemeticTrace t;
  CHECK_OK(datamunge_algorithms_memetic_max_cut_trace(4, &g, 4, 2, 7, 0, 0, &t));
  CHECK(t.n == 4 && t.graph.rows == 4 && t.generation_count == 3 && t.individual_count == 4 + 2 * 3);
  CHECK(t.draws[0].kind == 0 && t.draws[0].generation == -1 && t.generations[0].members == 4);
  CHECK(t.individuals[0].past_draw == 4 && t.generations[2].best_value == 4);
  const size_t exact = t.captured_entries;
  datamunge_algorithms_MemeticTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_memetic_max_cut_trace(4, &g, 4, 2, 7, 0, exact - 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "memetic complete capture");

  const int side[4] = {0, 1, 1, 0};
  double v = 0;
  CHECK_OK(datamunge_algorithms_memetic_cut_value(4, &g, side, 4, &v));
  CHECK(v == 2);
  const int bad_side[4] = {0, 2, 1, 0};
  CHECK_STATUS(datamunge_algorithms_memetic_cut_value(4, &g, bad_side, 4, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "memetic binary side");

  /* Missing reverse entry. */
  const size_t off2[3] = {0, 1, 1};
  const datamunge_algorithms_MemeticEdge e2[1] = {{1, 2.0}};
  datamunge_algorithms_MemeticGraph g2 = {2, (size_t*)off2, (datamunge_algorithms_MemeticEdge*)e2};
  CHECK_STATUS(datamunge_algorithms_memetic_validate(2, &g2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "memetic reverse weight multiplicity");
  CHECK_STATUS(datamunge_algorithms_memetic_max_cut_analyze(4, &g, 0, 3, 1, 0, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_memetic_max_cut_exact(4, &g, 3, &ex), DATAMUNGE_LENGTH_ERROR);

  datamunge_algorithms_MemeticGraph demo;
  CHECK_OK(datamunge_algorithms_memetic_demo_graph(&demo));
  CHECK(demo.rows == 16 && demo.offsets[16] > 0);
  CHECK_OK(datamunge_algorithms_memetic_validate(16, &demo));
  datamunge_algorithms_MemeticGraph_free(&demo);
  return check_finish();
}
