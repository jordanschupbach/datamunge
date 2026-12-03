/** @file signed_reversals_test.c
 *  @brief The C signed-reversal BFS: distances, chains, breakpoints, interval checks and policies. */
#include <datamunge/algorithms/signed_reversals.h>

#include <limits.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_SignedReversalRun r;
  const int one[3] = {-3, -2, -1}; /* one reversal of the whole array */
  CHECK_OK(datamunge_algorithms_signed_reversal_run(one, 3, datamunge_algorithms_SignedReversalOptions_default(), 1, &r));
  CHECK(r.distance == 1 && r.reversals_size == 1 && r.reversals[0].first == 0 && r.reversals[0].last == 2);
  CHECK(r.path_size == 2 && r.path[0].reversal.first == -1 && r.path_permutations[3] == 1 && r.path[1].breakpoints == 0);
  CHECK(r.layers_size == 1 && r.layers[0].expanded == 1 && r.states >= 2);
  datamunge_algorithms_SignedReversalRun_free(&r);
  datamunge_algorithms_SignedReversalRun_free(NULL);

  const int id[3] = {1, 2, 3};
  CHECK_OK(datamunge_algorithms_signed_reversal_run(id, 3, datamunge_algorithms_SignedReversalOptions_default(), 0, &r));
  CHECK(r.distance == 0 && r.states == 1 && r.generated == 0 && r.path == NULL);
  datamunge_algorithms_SignedReversalRun_free(&r);
  const int neg[1] = {-1};
  CHECK_OK(datamunge_algorithms_signed_reversal_run(neg, 1, datamunge_algorithms_SignedReversalOptions_default(), 0, &r));
  CHECK(r.distance == 1);
  datamunge_algorithms_SignedReversalRun_free(&r);
  const int hard[4] = {3, 1, 4, 2};
  CHECK_OK(datamunge_algorithms_signed_reversal_run(hard, 4, datamunge_algorithms_SignedReversalOptions_default(), 1, &r));
  CHECK(r.distance >= 3 && r.path_size == (size_t)r.distance + 1 && r.path_permutations[r.distance * 4 + 3] == 4);
  datamunge_algorithms_SignedReversalRun_free(&r);

  int b = 0;
  CHECK_OK(datamunge_algorithms_signed_breakpoints(hard, 4, &b));
  CHECK(b == 5);
  int p[4] = {1, 2, 3, 4};
  CHECK_OK(datamunge_algorithms_signed_apply_reversal(p, 4, 1, 2));
  CHECK(p[0] == 1 && p[1] == -3 && p[2] == -2 && p[3] == 4);
  CHECK_STATUS(datamunge_algorithms_signed_apply_reversal(p, 4, 2, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "reversal: interval");
  const int bad[2] = {INT_MIN, 1};
  CHECK_STATUS(datamunge_algorithms_signed_breakpoints(bad, 2, &b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "reversal: permutation");

  datamunge_algorithms_SignedReversalOptions o = {2, 0, 0};
  CHECK_STATUS(datamunge_algorithms_signed_reversal_run(id, 3, o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "reversal: genes");
  o.max_genes = 0;
  o.max_edges = 3;
  CHECK_STATUS(datamunge_algorithms_signed_reversal_run(hard, 4, o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "reversal: edges");
  o.max_edges = 0;
  o.max_states = 3;
  CHECK_STATUS(datamunge_algorithms_signed_reversal_run(hard, 4, o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "reversal: states");
  return check_finish();
}
