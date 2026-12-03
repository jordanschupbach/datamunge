/* C tests for datamunge/algorithms/min_conflicts.h. */
#include "../check.h"

#include <datamunge/algorithms/min_conflicts.h>

static int attacks(const int* q, int n) {
  int count = 0;
  for (int a = 0; a < n; ++a)
    for (int b = a + 1; b < n; ++b) {
      const int dc = q[a] - q[b];
      count += dc == 0 || dc == b - a || dc == a - b;
    }
  return count;
}

int main(void) {
  datamunge_algorithms_NQueensResult r;
  CHECK_OK(datamunge_algorithms_min_conflicts_nqueens(8, 1000, 42, &r));
  CHECK(r.queen_count == 8 && r.solved && attacks(r.queens, 8) == 0 && r.steps <= 1000);
  datamunge_algorithms_NQueensResult_free(&r);
  CHECK_OK(datamunge_algorithms_min_conflicts_nqueens(0, 5, 1, &r));
  CHECK(r.solved && r.queens == NULL && r.queen_count == 0);
  datamunge_algorithms_NQueensResult_free(&r);
  CHECK_OK(datamunge_algorithms_min_conflicts_nqueens(3, 20, 1, &r));
  CHECK(!r.solved && r.steps == 20);
  datamunge_algorithms_NQueensResult_free(&r);
  CHECK_STATUS(datamunge_algorithms_min_conflicts_nqueens(-1, 5, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "min_conflicts: negative size or step cap");

  datamunge_algorithms_NQueensTrace t;
  CHECK_OK(datamunge_algorithms_min_conflicts_nqueens_trace(6, 200, 9, 0, &t));
  CHECK(t.n == 6 && t.seed == 9 && t.move_count >= 6 && t.moves[0].initialization && t.moves[0].column_before == -1);
  CHECK(t.moves[0].cost_count == 6 && t.moves[0].conflicts_before == 0 && t.moves[5].initialization);
  CHECK(t.result.solved == (t.moves[t.move_count - 1].conflicts_after == 0));
  const size_t exact = t.captured_entries;
  datamunge_algorithms_NQueensTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_min_conflicts_nqueens_trace(6, 200, 9, exact - 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "min_conflicts: capture quota exceeded");
  CHECK(t.moves == NULL);
  return check_finish();
}
