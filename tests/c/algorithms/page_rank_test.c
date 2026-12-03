/** @file page_rank_test.c
 *  @brief C tests for PageRank power iteration. */
#include <datamunge/algorithms/page_rank.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_PageRankOptions d = datamunge_algorithms_page_rank_default_options();
  CHECK(d.damping == .85 && d.tolerance == 1e-12 && d.max_iterations == 1000 && d.max_trace_entries == 1000000);
  datamunge_algorithms_PageRankEdge e[3];
  datamunge_algorithms_page_rank_demo_edges(e);
  CHECK(e[2].source == 2 && e[2].destination == 2);
  double s[3];
  datamunge_algorithms_PageRankRun r;
  CHECK_OK(datamunge_algorithms_page_rank_run(3, e, 3, d, s, &r));
  CHECK(r.converged && r.edge_transfers == 3 * r.iterations && r.dangling_checks == 3 * r.iterations);
  CHECK_NEAR(s[0] + s[1] + s[2], 1.0, 1e-12);
  CHECK_NEAR(s[0], 0.05, 1e-12);
  CHECK_NEAR(s[2], 0.9, 1e-11);
  /* a directed 3-cycle is uniform */
  const datamunge_algorithms_PageRankEdge cyc[3] = {{0, 1}, {1, 2}, {2, 0}};
  CHECK_OK(datamunge_algorithms_page_rank_run(3, cyc, 3, d, s, &r));
  CHECK(r.iterations == 1 && r.last_change == 0 && s[1] == 1.0 / 3.0);
  /* all-dangling graph stays uniform */
  CHECK_OK(datamunge_algorithms_page_rank_run(3, NULL, 0, d, s, &r));
  CHECK_NEAR(s[0], 1.0 / 3.0, 1e-16);
  CHECK_OK(datamunge_algorithms_page_rank_run(0, NULL, 0, d, NULL, &r));
  CHECK(r.converged && r.iterations == 0);
  datamunge_algorithms_PageRankTrace t;
  CHECK_OK(datamunge_algorithms_page_rank_trace(3, e, 3, d, s, &r, &t));
  CHECK(t.iteration_count == r.iterations && t.transfer_count == r.edge_transfers);
  CHECK(t.captured_entries == 4 + 6 + 6 + r.iterations * 7 + r.edge_transfers);
  CHECK(t.before[0] == 1.0 / 3.0 && t.iterations[0].transfer_end == 3);
  datamunge_algorithms_PageRankTrace_free(&t);
  datamunge_algorithms_PageRankOptions small = d;
  small.max_trace_entries = 20;
  CHECK_STATUS(datamunge_algorithms_page_rank_trace(3, e, 3, small, s, &r, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "PageRank: actual capture quota");
  CHECK(t.iterations == NULL && t.transfer_count == 0);
  const datamunge_algorithms_PageRankEdge bad[1] = {{0, 3}};
  CHECK_STATUS(datamunge_algorithms_page_rank_run(3, bad, 1, d, s, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "PageRank: endpoint out of range");
  small = d;
  small.damping = 1;
  CHECK_STATUS(datamunge_algorithms_page_rank_run(3, e, 3, small, s, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "PageRank: complete finite numerical controls required");
  return check_finish();
}
