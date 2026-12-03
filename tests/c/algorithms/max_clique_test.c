/* C tests for datamunge/algorithms/max_clique.h. */
#include "../check.h"

#include <datamunge/algorithms/max_clique.h>

int main(void) {
  datamunge_algorithms_MaxCliqueGraph demo;
  CHECK_OK(datamunge_algorithms_max_clique_demo_graph(&demo));
  CHECK(demo.rows == 8 && demo.neighbour_count == 21);

  datamunge_algorithms_MaxCliqueAnalysis a;
  CHECK_OK(datamunge_algorithms_max_clique_analyze(8, demo.rows, demo.offsets, demo.neighbours, 0, &a));
  CHECK(a.clique_size == 4 && a.clique[0] == 0 && a.clique[1] == 1 && a.clique[2] == 2 && a.clique[3] == 3);
  CHECK(a.complete && a.upper_bound == 4 && a.edges == 11 && a.work.nodes > 0);
  datamunge_algorithms_MaxCliqueAnalysis_free(&a);

  CHECK_OK(datamunge_algorithms_max_clique_analyze(8, demo.rows, demo.offsets, demo.neighbours, 1, &a));
  CHECK(!a.complete && a.work.nodes == 1 && a.clique_size == 0 && a.upper_bound >= 4);
  datamunge_algorithms_MaxCliqueAnalysis_free(&a);

  datamunge_algorithms_MaxCliqueTrace t;
  CHECK_OK(datamunge_algorithms_max_clique_trace(8, demo.rows, demo.offsets, demo.neighbours, 0, 0, &t));
  CHECK(t.n == 8 && t.input.neighbour_count == 21 && t.node_count == t.analysis.work.nodes);
  CHECK(t.colour_check_count == t.analysis.work.colour_checks && t.nodes[0].candidate_count == 8);
  CHECK(t.decision_count > 0 && t.analysis.clique_size == 4);
  const size_t exact = t.captured_entries;
  datamunge_algorithms_MaxCliqueTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_max_clique_trace(8, demo.rows, demo.offsets, demo.neighbours, 0, exact - 1, &t),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "maximum-clique complete capture");
  CHECK(t.nodes == NULL);

  /* Asymmetric, duplicate and self entries normalise to sorted simple lists. */
  const size_t off[4] = {0, 3, 3, 4};
  const int nb[4] = {2, 0, 2, 1};
  datamunge_algorithms_MaxCliqueGraph norm;
  CHECK_OK(datamunge_algorithms_max_clique_normalize(3, 3, off, nb, &norm));
  CHECK(norm.neighbour_count == 4 && norm.offsets[1] == 1 && norm.neighbours[0] == 2 && norm.neighbours[1] == 2);
  datamunge_algorithms_MaxCliqueGraph_free(&norm);
  CHECK_STATUS(datamunge_algorithms_max_clique_normalize(2, 3, off, nb, &norm), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "maximum-clique row count");
  const int bad[4] = {2, 0, 3, 1};
  CHECK_STATUS(datamunge_algorithms_max_clique_analyze(3, 3, off, bad, 0, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "maximum-clique neighbour");
  CHECK_OK(datamunge_algorithms_max_clique_analyze(0, 0, NULL, NULL, 0, &a));
  CHECK(a.clique_size == 0 && a.complete && a.work.nodes == 1);
  datamunge_algorithms_MaxCliqueAnalysis_free(&a);

  datamunge_algorithms_MaxCliqueDensityStudy s;
  CHECK_OK(datamunge_algorithms_max_clique_density_study(&s));
  CHECK(s.row_count == 9 && s.rows[0].percent == 10 && s.rows[8].percent == 90);
  CHECK(s.rows[0].analysis.clique_size <= s.rows[8].analysis.clique_size);
  datamunge_algorithms_MaxCliqueDensityStudy_free(&s);
  datamunge_algorithms_MaxCliqueGraph_free(&demo);
  return check_finish();
}
