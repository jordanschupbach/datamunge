/** @file lex_bfs_test.c
 *  @brief C tests for Lex-BFS and the PEO checker. */
#include <datamunge/algorithms/lex_bfs.h>
#include "../check.h"

int main(void) {
  /* path 0-1-2 plus chord-free 4-cycle elsewhere: use a 4-cycle 0-1-2-3-0 (not chordal) */
  const size_t off[] = {0, 2, 3, 4, 4};
  const int tg[] = {1, 3, 2, 3};
  int order[4];
  datamunge_algorithms_LexBFSWork w;
  CHECK_OK(datamunge_algorithms_lex_bfs_analyze(4, off, 4, tg, order, &w));
  CHECK(order[0] == 3 && w.emitted == 4 && w.neighbor_tests == 6 && w.matrix_cells == 16 && w.adjacency_entries == 4);
  datamunge_algorithms_PerfectEliminationCheck r;
  const int rev[] = {order[3], order[2], order[1], order[0]};
  CHECK_OK(datamunge_algorithms_check_perfect_elimination_order(4, off, 4, tg, rev, 4, &r));
  CHECK(!r.valid && r.vertex >= 0 && r.neighbor_pairs >= 1);
  /* path is chordal */
  const size_t poff[] = {0, 1, 2, 2};
  const int ptg[] = {1, 2};
  CHECK_OK(datamunge_algorithms_lex_bfs_analyze(3, poff, 3, ptg, order, NULL));
  const int prev[] = {order[2], order[1], order[0]};
  CHECK_OK(datamunge_algorithms_check_perfect_elimination_order(3, poff, 3, ptg, prev, 3, &r));
  CHECK(r.valid && r.vertex == -1);
  const int dup[] = {0, 0, 1};
  CHECK_STATUS(datamunge_algorithms_check_perfect_elimination_order(3, poff, 3, ptg, dup, 3, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "PEO complete permutation");
  CHECK_STATUS(datamunge_algorithms_check_perfect_elimination_order(3, poff, 3, ptg, dup, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "PEO complete permutation shape");
  CHECK_STATUS(datamunge_algorithms_lex_bfs_analyze(2, poff, 3, ptg, order, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Lex-BFS complete graph shape");
  const int badt[] = {5, 2};
  CHECK_STATUS(datamunge_algorithms_lex_bfs_analyze(3, poff, 3, badt, order, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Lex-BFS endpoint range");

  datamunge_algorithms_LexBFSTrace t;
  CHECK_OK(datamunge_algorithms_lex_bfs_trace(4, off, 4, tg, 0, &t));
  CHECK(t.stage_count == 5 && t.stages[0].selected == -1 && t.blocks[0].member_count == 4);
  CHECK(t.classification_count == 6 && t.matrix[0 * 4 + 1] == 1 && t.matrix[1 * 4 + 0] == 1 && t.matrix[0 * 4 + 2] == 0);
  CHECK(t.captured_entries == 4 + 32 + 4 + 1 && t.order[0] == 3 && t.stages[4].block_count == 0);
  CHECK(t.member_count == 4 + 3 + 2 + 1);
  datamunge_algorithms_LexBFSTrace_free(&t);
  CHECK(t.matrix == NULL);
  CHECK_STATUS(datamunge_algorithms_lex_bfs_trace(4, off, 4, tg, 40, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Lex-BFS complete capture quota");
  const size_t eoff[] = {0};
  CHECK_OK(datamunge_algorithms_lex_bfs_trace(0, eoff, 0, NULL, 0, &t));
  CHECK(t.stage_count == 1 && t.stages[0].block_count == 0);
  datamunge_algorithms_LexBFSTrace_free(&t);
  datamunge_algorithms_LexBFSTrace_free(NULL);
  return check_finish();
}
