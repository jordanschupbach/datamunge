/* C tests for datamunge/algorithms/lll.h. */
#include "../check.h"

#include <datamunge/algorithms/lll.h>
#include <limits.h>

int main(void) {
  /* Classic example: {1,1,1},{-1,0,2},{3,5,6} reduces to {0,1,0},{1,0,1},{-1,0,2}. */
  const long long b[9] = {1, 1, 1, -1, 0, 2, 3, 5, 6};
  long long r[9];
  CHECK_OK(datamunge_algorithms_lll_reduce(b, 3, 3, .75, r));
  CHECK(r[0] == 0 && r[1] == 1 && r[2] == 0);
  CHECK(r[3] == 1 && r[4] == 0 && r[5] == 1);
  CHECK(r[6] == -1 && r[7] == 0 && r[8] == 2);

  datamunge_algorithms_LLLAnalysis a;
  CHECK_OK(datamunge_algorithms_lll_analyze(b, 3, 3, .75, 100000, &a));
  CHECK(a.stop == DATAMUNGE_ALGORITHMS_LLL_COMPLETED && a.observed_size_reduced && a.observed_lovasz);
  /* basis = U * original */
  int ok = 1;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      long long s = 0;
      for (int k = 0; k < 3; ++k) s += a.transform[i * 3 + k] * b[k * 3 + j];
      ok &= s == a.basis[i * 3 + j];
    }
  CHECK(ok);
  CHECK(a.initial_squared_norms[2] == 70 && a.final_squared_norms[0] == 1 && a.work.swaps > 0);
  datamunge_algorithms_LLLAnalysis_free(&a);

  CHECK_OK(datamunge_algorithms_lll_analyze(b, 3, 3, .75, 1, &a));
  CHECK(a.stop == DATAMUNGE_ALGORITHMS_LLL_STEP_LIMIT && a.work.outer_steps == 1);
  datamunge_algorithms_LLLAnalysis_free(&a);

  datamunge_algorithms_LLLTrace t;
  CHECK_OK(datamunge_algorithms_lll_trace(b, 3, 3, .75, 100000, 0, &t));
  CHECK(t.state_count >= 2 && t.event_count > 0 && t.original[8] == 6 && t.delta == .75);
  CHECK(t.events[t.event_count - 1].state == t.state_count - 1);
  const size_t exact = t.captured_entries;
  datamunge_algorithms_LLLTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_lll_trace(b, 3, 3, .75, 100000, exact - 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "LLL actual capture quota");

  CHECK_STATUS(datamunge_algorithms_lll_analyze(b, 3, 3, .25, 10, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LLL delta strictly in(.25,1)");
  CHECK_STATUS(datamunge_algorithms_lll_analyze(b, 3, 2, .75, 10, &a), DATAMUNGE_INVALID_ARGUMENT);
  const long long dep[4] = {1, 2, 2, 4};
  CHECK_STATUS(datamunge_algorithms_lll_analyze(dep, 2, 2, .75, 10, &a), DATAMUNGE_DOMAIN_ERROR);
  const long long big[4] = {1, 0, LLONG_MAX, 1}; /* multiplier 2^63 is out of range */
  CHECK_STATUS(datamunge_algorithms_lll_analyze(big, 2, 2, .75, 10, &a), DATAMUNGE_OVERFLOW);
  CHECK(a.basis == NULL);
  CHECK_OK(datamunge_algorithms_lll_analyze(NULL, 0, 0, .75, 10, &a));
  CHECK(a.rows == 0 && a.stop == DATAMUNGE_ALGORITHMS_LLL_COMPLETED);
  datamunge_algorithms_LLLAnalysis_free(&a);
  return check_finish();
}
