/** @file cyk_parser_test.c
 *  @brief The C CYK parser: recognition of a^n b^n, shapes, charts, parse trees and errors. */
#include <datamunge/algorithms/cyk_parser.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  /* S -> A T | A B, T -> S B, A -> 'a', B -> 'b' : the language a^n b^n, n >= 1. */
  const datamunge_algorithms_CykTerminalRule unary[] = {{'a', 1}, {'b', 2}};
  const int binary[][3] = {{0, 1, 3}, {0, 1, 2}, {3, 0, 2}};
  const datamunge_algorithms_CNFGrammar g = {0, unary, 2, binary, 3};
  bool ok = false;
  CHECK_OK(datamunge_algorithms_cyk_recognize(&g, "aabb", 4, &ok));
  CHECK(ok);
  CHECK_OK(datamunge_algorithms_cyk_recognize(&g, "aab", 3, &ok));
  CHECK(!ok);
  CHECK_OK(datamunge_algorithms_cyk_recognize(&g, "", 0, &ok));
  CHECK(!ok);

  datamunge_algorithms_CykShape shape;
  CHECK_OK(datamunge_algorithms_cyk_shape(4, 4, 3, &shape));
  CHECK(shape.cells == 10 && shape.splits == 10 && shape.state_slots == 40 && shape.max_rule_tests == 30);
  CHECK_STATUS(datamunge_algorithms_cyk_shape(4, 0, 3, &shape), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CYK: nonterminal count must include start");

  datamunge_algorithms_CykAnalysis a;
  CHECK_OK(datamunge_algorithms_cyk_analyze(&g, "aabb", 4, 0, 0, &a));
  CHECK(a.accepted && a.cell_count == 10 && a.nonterminal_count == 4 && a.work.terminal_lookups == 4);
  size_t memberships = 0;
  for (size_t c = 0; c < a.cell_count; ++c) memberships += a.cells[c].entry_count;
  CHECK(a.work.split_points == 10 && a.work.new_states == memberships);
  size_t index = 0;
  CHECK_OK(datamunge_algorithms_cyk_cell_index(4, a.cell_count, 0, 4, &index));
  CHECK(index == 9 && a.cells[9].begin == 0 && a.cells[9].length == 4);
  CHECK(a.cells[9].entry_count == 1 && a.cells[9].entries[0].nonterminal == 0 && a.cells[9].entries[0].left_length == 1);
  CHECK_STATUS(datamunge_algorithms_cyk_cell_index(4, a.cell_count, 2, 3, &index), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "CYK: invalid cell span");
  CHECK_STATUS(datamunge_algorithms_cyk_check_cell(0, 1, 0, 2), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_algorithms_CykParseNode* nodes = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_algorithms_cyk_first_parse(&a, 0, &nodes, &count));
  CHECK(count == 7 && nodes[0].nonterminal == 0 && nodes[0].length == 4 && nodes[0].left_child == 1);
  CHECK(nodes[1].terminal == 'a' && nodes[1].left_child == SIZE_MAX);
  datamunge_free(nodes);
  CHECK_STATUS(datamunge_algorithms_cyk_first_parse(&a, 6, &nodes, &count), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "CYK: complete parse-node cap exceeded");
  a.accepted = false;
  CHECK_STATUS(datamunge_algorithms_cyk_first_parse(&a, 0, &nodes, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CYK: inconsistent root acceptance");
  a.accepted = true;
  datamunge_algorithms_CykAnalysis_free(&a);

  CHECK_STATUS(datamunge_algorithms_cyk_analyze(&g, "aabb", 4, 39, 0, &a), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "CYK: complete potential capacity cap exceeded");
  CHECK_OK(datamunge_algorithms_cyk_analyze(&g, "ab", 2, 0, 0, &a));
  CHECK(a.accepted);
  datamunge_algorithms_CykAnalysis_free(&a);
  return check_finish();
}
