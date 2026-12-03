/* C tests for datamunge/algorithms/matrix_chain.h. */
#include "../check.h"

#include <datamunge/algorithms/matrix_chain.h>
#include <limits.h>

int main(void) {
  size_t n = 0;
  const int* d = datamunge_algorithms_matrix_chain_demo_dimensions(&n);
  CHECK(n == 7 && d[0] == 30 && d[6] == 25);
  datamunge_algorithms_MatrixChainAnalysis a;
  CHECK_OK(datamunge_algorithms_matrix_chain_analyze(d, n, &a));
  CHECK(a.cost == 15125);
  CHECK_STR(a.parenthesization, "((A1(A2A3))((A4A5)A6))");
  CHECK(a.side == 7 && a.work.trials == 35 && a.work.cells == 15);
  CHECK(a.costs[1 * 7 + 6] == 15125 && a.splits[1 * 7 + 6] == 3);
  datamunge_algorithms_MatrixChainAnalysis_free(&a);

  CHECK_OK(datamunge_algorithms_matrix_chain_analyze(NULL, 0, &a));
  CHECK(a.cost == 0);
  CHECK_STR(a.parenthesization, "");
  datamunge_algorithms_MatrixChainAnalysis_free(&a);
  const int one[] = {4, 5};
  CHECK_OK(datamunge_algorithms_matrix_chain_analyze(one, 2, &a));
  CHECK_STR(a.parenthesization, "A1");
  datamunge_algorithms_MatrixChainAnalysis_free(&a);
  const int bad[] = {3, 0, 2};
  CHECK_STATUS(datamunge_algorithms_matrix_chain_analyze(bad, 3, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "matrix-chain dimensions must be positive");
  const int huge[] = {INT_MAX, INT_MAX, INT_MAX, INT_MAX, INT_MAX};
  CHECK_STATUS(datamunge_algorithms_matrix_chain_analyze(huge, 5, &a), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "matrix-chain full cost exceeds LLONG_MAX");

  long long c = 0;
  const int abc[] = {10, 100, 5, 50};
  CHECK_OK(datamunge_algorithms_matrix_chain_left_cost(abc, 4, &c));
  CHECK(c == 10 * 100 * 5 + 10 * 5 * 50);
  CHECK_OK(datamunge_algorithms_matrix_chain_right_cost(abc, 4, &c));
  CHECK(c == 100 * 5 * 50 + 10 * 100 * 50);

  datamunge_algorithms_MatrixChainTrace t;
  CHECK_OK(datamunge_algorithms_matrix_chain_trace(abc, 4, 0, &t));
  CHECK(t.trial_count == 4 && t.commit_count == 3 && t.analysis.cost == 7500);
  CHECK(t.captured_entries == 4 + 2 * 16 + 3 + 4);
  datamunge_algorithms_MatrixChainTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_matrix_chain_trace(abc, 4, 42, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "matrix-chain complete capture exceeds quota");
  CHECK_OK(datamunge_algorithms_matrix_chain_trace(abc, 4, 43, &t));
  datamunge_algorithms_MatrixChainTrace_free(&t);
  return check_finish();
}
