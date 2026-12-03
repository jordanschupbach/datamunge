/** @file sss_star_test.c
 *  @brief C tests for SSS* (MT-SSS*) search. */
#include <datamunge/algorithms/sss_star.h>
#include <math.h>
#include "../check.h"

int main(void) {
  /* max( min(3, 5), min(2, 9) ) = 3 */
  datamunge_algorithms_GameNode n[7] = {
      {false, 0, 1, 2}, {false, 0, 3, 2}, {false, 0, 5, 2}, {true, 3, 0, 0}, {true, 5, 0, 0}, {true, 2, 0, 0}, {true, 9, 0, 0}};
  datamunge_algorithms_GameTree t = {n, 7};
  datamunge_algorithms_SSSOptions o = datamunge_algorithms_SSSOptions_default();
  CHECK(o.max_depth == 256 && o.max_probes == 100000);
  datamunge_algorithms_SSSRun r;
  CHECK_OK(datamunge_algorithms_sss_star_run(&t, true, 1, &o, true, &r));
  CHECK(r.converged && r.result.value == 3 && r.lower == 3 && r.upper == 3 && r.result.best_child == -1);
  CHECK(r.preflight_nodes == 7 && r.preflight_leaf_reads == 4 && r.probes == r.history_count && r.probes >= 2);
  CHECK(r.history[0].beta == 10 && r.history[0].alpha == 9 && r.bound_count > 0 && r.bounds[r.bound_count - 1].node == 0);
  datamunge_algorithms_SSSRun_free(&r);
  CHECK(r.history == NULL);
  datamunge_algorithms_GameResult g;
  CHECK_OK(datamunge_algorithms_sss_star(&t, true, 1, &g));
  CHECK(g.value == 3);
  CHECK_OK(datamunge_algorithms_sss_star(&t, false, 1, &g));
  /* min( max(3,5), max(2,9) ) = 5 */
  CHECK(g.value == 5);
  o.max_probes = 0;
  CHECK_OK(datamunge_algorithms_sss_star_run(&t, true, 1, &o, false, &r));
  CHECK(!r.converged && r.result.value == 10 && isinf(r.upper));
  datamunge_algorithms_SSSRun_free(&r);
  datamunge_algorithms_SSSRun_free(NULL);
  o = datamunge_algorithms_SSSOptions_default();

  CHECK_STATUS(datamunge_algorithms_sss_star_run(&t, true, 0, &o, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SSS: resolution");
  CHECK_STATUS(datamunge_algorithms_sss_star_run(&t, true, 2, &o, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SSS: leaf gaps below resolution");
  n[6].value = NAN;
  CHECK_STATUS(datamunge_algorithms_sss_star_run(&t, true, 1, &o, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SSS: finite terminal leaf");
  n[6].value = 9;
  o.max_depth = 1;
  CHECK_STATUS(datamunge_algorithms_sss_star_run(&t, true, 1, &o, false, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SSS: depth");
  o = datamunge_algorithms_SSSOptions_default();
  o.max_nodes = 3;
  CHECK_STATUS(datamunge_algorithms_sss_star_run(&t, true, 1, &o, false, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SSS: nodes");
  o = datamunge_algorithms_SSSOptions_default();
  n[2].first_child = 3; /* shares leaves with node 1 */
  CHECK_STATUS(datamunge_algorithms_sss_star_run(&t, true, 1, &o, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SSS: node reached twice");
  n[2].first_child = 6;
  CHECK_STATUS(datamunge_algorithms_sss_star_run(&t, true, 1, &o, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SSS: child index out of range");

  datamunge_algorithms_GameTree ex;
  CHECK_OK(datamunge_algorithms_sss_example_tree(3, 7, 0, &ex));
  CHECK(ex.count > 8 && !ex.nodes[0].leaf && ex.nodes[0].child_count >= 2 && ex.nodes[0].child_count <= 4);
  CHECK_OK(datamunge_algorithms_sss_star(&ex, true, 1, &g));
  datamunge_algorithms_GameResult mm;
  CHECK_OK(datamunge_algorithms_minimax(&ex, true, &mm));
  CHECK(g.value == mm.value);
  datamunge_algorithms_GameTree_free(&ex);
  CHECK_OK(datamunge_algorithms_sss_example_tree(0, 7, 0, &ex));
  CHECK(ex.count == 1 && ex.nodes[0].leaf);
  datamunge_algorithms_GameTree_free(&ex);
  CHECK_STATUS(datamunge_algorithms_sss_example_tree(11, 7, 0, &ex), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SSS: fixture depth");
  CHECK_STATUS(datamunge_algorithms_sss_example_tree(5, 7, 10, &ex), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SSS: fixture nodes");
  return check_finish();
}
