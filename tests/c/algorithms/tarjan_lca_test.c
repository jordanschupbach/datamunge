/* C tests for datamunge/algorithms/tarjan_lca.h */
#include <datamunge/algorithms/tarjan_lca.h>
#include <string.h>

#include "../check.h"

int main(void) {
  /*      0
   *     / \
   *    1   2
   *   / \
   *  3   4      */
  const datamunge_algorithms_TarjanLCAPair e[4] = {{0, 1}, {0, 2}, {1, 3}, {1, 4}};
  const datamunge_algorithms_TarjanLCAPair q[4] = {{3, 4}, {3, 2}, {4, 4}, {1, 3}};
  datamunge_algorithms_TarjanLCARun r;
  CHECK_OK(datamunge_algorithms_tarjan_lca_trace(5, 0, e, 4, q, 4, NULL, &r));
  CHECK(r.lca_count == 4 && r.lca[0] == 1 && r.lca[1] == 0 && r.lca[2] == 4 && r.lca[3] == 1);
  CHECK(r.node_count == 5 && r.entered[0] == 0 && r.entered[1] == 1 && r.entered[2] == 3);
  CHECK(r.finished[0] == 3 && r.finished[4] == 0);
  CHECK(r.preflight_nodes == 5 && r.preflight_edges == 8 && r.unions == 4);
  CHECK(r.query_visits == 8 && r.answer_writes == 5); /* the self query is answered twice */
  CHECK(r.step_count > 0 && strcmp(r.steps[0].action, "enter") == 0 && r.steps[0].other == 5);
  datamunge_algorithms_TarjanLCARun_free(&r);
  datamunge_algorithms_TarjanLCARun_free(NULL);

  CHECK_OK(datamunge_algorithms_tarjan_lca_run(1, 0, NULL, 0, NULL, 0, NULL, &r));
  CHECK(r.node_count == 1 && r.lca_count == 0 && r.steps == NULL);
  datamunge_algorithms_TarjanLCARun_free(&r);

  CHECK_STATUS(datamunge_algorithms_tarjan_lca_run(5, 5, e, 4, q, 4, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LCA tree/root count");
  const datamunge_algorithms_TarjanLCAPair cyc[4] = {{0, 1}, {1, 2}, {2, 0}, {3, 4}};
  CHECK_STATUS(datamunge_algorithms_tarjan_lca_run(5, 0, cyc, 4, q, 4, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LCA cycle/duplicate");
  const datamunge_algorithms_TarjanLCAPair loop[4] = {{0, 1}, {1, 1}, {2, 0}, {3, 4}};
  CHECK_STATUS(datamunge_algorithms_tarjan_lca_run(5, 0, loop, 4, q, 4, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LCA tree endpoints/loop");
  const datamunge_algorithms_TarjanLCAPair bad[1] = {{0, 5}};
  CHECK_STATUS(datamunge_algorithms_tarjan_lca_run(5, 0, e, 4, bad, 1, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LCA query endpoint");
  datamunge_algorithms_TarjanLCAOptions o = datamunge_algorithms_TarjanLCAOptions_default();
  o.max_queries = 3;
  CHECK_STATUS(datamunge_algorithms_tarjan_lca_run(5, 0, e, 4, q, 4, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "LCA geometry");
  o = datamunge_algorithms_TarjanLCAOptions_default();
  o.max_records = 3;
  CHECK_STATUS(datamunge_algorithms_tarjan_lca_trace(5, 0, e, 4, q, 4, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "LCA history");
  return check_finish();
}
