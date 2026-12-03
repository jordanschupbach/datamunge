/** @file network_analysis_test.c
 *  @brief The C PageRank system assembly: entries, transpose, duplicates and errors. */
#include <datamunge/algorithms/network_analysis.h>

#include "../check.h"

int main(void) {
  /* 0 -> 1, 0 -> 2, 1 -> 2, 2 -> 0 with alpha = 0.5. */
  const size_t e[] = {0, 1, 0, 2, 1, 2, 2, 0};
  datamunge_algorithms_PageRankSystem s;
  CHECK_OK(datamunge_algorithms_page_rank_system(3, e, 4, 0.5, &s));
  CHECK(s.n == 3 && s.matrix.nnz == 7 && s.transpose.nnz == 7);
  CHECK(s.matrix.row_ptr[0] == 0 && s.matrix.row_ptr[3] == 7);
  /* Row 0 of A: (0,0)=1, (0,2)=-0.5. */
  CHECK(s.matrix.row_ptr[1] == 2 && s.matrix.col_idx[0] == 0 && s.matrix.values[0] == 1.0);
  CHECK(s.matrix.col_idx[1] == 2 && s.matrix.values[1] == -0.5);
  /* Row 0 of A^T: (0,0)=1, (0,1)=-0.25, (0,2)=-0.25. */
  CHECK(s.transpose.row_ptr[1] == 3 && s.transpose.values[1] == -0.25 && s.transpose.values[2] == -0.25);
  for (size_t i = 0; i < 3; ++i) CHECK_NEAR(s.rhs[i], 0.5 / 3.0, 0);
  datamunge_algorithms_PageRankSystem_free(&s);
  CHECK(s.rhs == NULL);

  /* Duplicate edges sum; a self loop merges with the identity. */
  const size_t d[] = {0, 1, 0, 1, 1, 1};
  CHECK_OK(datamunge_algorithms_page_rank_system(2, d, 3, 0.5, &s));
  CHECK(s.matrix.nnz == 3 && s.matrix.values[2] == 0.5 && s.matrix.values[1] == -0.5);
  datamunge_algorithms_PageRankSystem_free(&s);

  CHECK_OK(datamunge_algorithms_page_rank_system(0, NULL, 0, 0.85, &s));
  CHECK(s.matrix.nnz == 0 && s.matrix.row_ptr[0] == 0);
  datamunge_algorithms_PageRankSystem_free(&s);

  const size_t bad[] = {0, 3};
  CHECK_STATUS(datamunge_algorithms_page_rank_system(2, bad, 1, 0.5, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "network analysis: endpoint out of range");
  CHECK_STATUS(datamunge_algorithms_page_rank_system(3, e, 4, 1.0, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "page_rank_system: damping must be in [0, 1)");
  CHECK_STATUS(datamunge_algorithms_page_rank_system(3, e, 2, 0.5, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "page_rank_system: every vertex needs an out-edge");
  CHECK(s.rhs == NULL);
  datamunge_algorithms_PageRankSystem_free(NULL);
  return check_finish();
}
