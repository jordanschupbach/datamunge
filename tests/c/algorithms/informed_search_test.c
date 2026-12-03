/* C tests for datamunge/algorithms/informed_search.h */
#include "../check.h"
#include <datamunge/algorithms/informed_search.h>

int main(void) {
  const datamunge_algorithms_InformedSearchEdge e1[] = {{0, 1, 3.0}};
  const double h1[] = {3.0, 0.0};
  const datamunge_algorithms_InformedSearchEdge e2[] = {{0, 1, 1.0}, {1, 2, 5.0}, {0, 3, 2.0}};
  const double h2[] = {2.0, 5.0, 0.0, 0.0};
  const size_t goals[] = {2, 3};
  datamunge_algorithms_InformedSearchResult r;
  datamunge_algorithms_InformedSearchTrace t;
  const datamunge_algorithms_InformedSearchEdge bad[] = {{0, 1, -1.0}};
  const datamunge_algorithms_InformedSearchEdge huge[] = {{0, 1, 1e308}, {1, 0, 1e308}};
  const double hinf[] = {INFINITY, 0.0};
  const double hz[] = {0.0, 0.0};
  const size_t g0 = 0, g5 = 5, g1 = 1;

  CHECK_OK(datamunge_algorithms_a_star_search(2, e1, 1, 0, 1, h1, 2, &r));
  CHECK(r.found && r.cost == 3.0 && r.path_size == 2 && r.path[0] == 0 && r.path[1] == 1 && r.expanded == 2);
  datamunge_algorithms_InformedSearchResult_free(&r);

  CHECK_OK(datamunge_algorithms_b_star_search(4, e2, 3, 0, goals, 2, h2, 4, &r));
  CHECK(r.found && r.cost == 2.0 && r.path_size == 2 && r.path[1] == 3);
  datamunge_algorithms_InformedSearchResult_free(&r);

  CHECK_OK(datamunge_algorithms_b_star_search_trace(2, e1, 1, 0, &g1, 1, h1, 2, &t));
  CHECK(t.expansion_count == 2 && t.expansions[0].vertex == 0 && t.expansions[1].path_cost == 3.0);
  CHECK(t.expansions[0].priority == 3.0 && t.expansions[0].queued == 0);
  CHECK(t.result.cost == 3.0);
  datamunge_algorithms_InformedSearchTrace_free(&t);

  /* unreachable */
  CHECK_OK(datamunge_algorithms_a_star_search(2, e1, 1, 1, 0, h1, 2, &r));
  CHECK(!r.found && r.cost == 0.0 && r.path_size == 0 && r.expanded == 1);
  datamunge_algorithms_InformedSearchResult_free(&r);
  /* start is a goal */
  CHECK_OK(datamunge_algorithms_a_star_search(2, e1, 1, 0, 0, h1, 2, &r));
  CHECK(r.found && r.path_size == 1 && r.path[0] == 0);
  datamunge_algorithms_InformedSearchResult_free(&r);

  CHECK_STATUS(datamunge_algorithms_b_star_search(2, e1, 1, 0, goals, 0, h1, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "informed search: no goals");
  CHECK_STATUS(datamunge_algorithms_a_star_search(2, e1, 1, 0, g5, h1, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "informed search: invalid goal");
  CHECK_STATUS(datamunge_algorithms_a_star_search(2, e1, 1, 2, g0, h1, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "informed search: invalid input dimensions or start");
  CHECK_STATUS(datamunge_algorithms_a_star_search(2, e1, 1, 0, 1, hinf, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "informed search: nonfinite heuristic");
  CHECK_STATUS(datamunge_algorithms_a_star_search(2, bad, 1, 0, 1, hz, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "informed search: invalid edge");
  {
    const datamunge_algorithms_InformedSearchEdge chain[] = {{0, 1, 1e308}, {1, 2, 1e308}};
    const double h3[] = {0.0, 0.0, 0.0};
    CHECK_STATUS(datamunge_algorithms_a_star_search(3, chain, 2, 0, 2, h3, 3, &r), DATAMUNGE_OVERFLOW);
    CHECK_STR(datamunge_last_error(), "informed search: path cost overflow");
  }
  {
    const double hbig[] = {0.0, 1e308};
    CHECK_STATUS(datamunge_algorithms_a_star_search(2, huge, 2, 0, 0 + 1, hbig, 2, &r), DATAMUNGE_OVERFLOW);
    CHECK_STR(datamunge_last_error(), "informed search: priority overflow");
  }
  return check_finish();
}
