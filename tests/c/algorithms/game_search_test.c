/** @file game_search_test.c
 *  @brief C tests for datamunge/algorithms/game_search.h. */
#include <datamunge/algorithms/game_search.h>
#include <math.h>
#include <string.h>

#include "../check.h"

static datamunge_text T(const char* s) {
  datamunge_text t;
  t.data = s;
  t.size = strlen(s);
  return t;
}

int main(void) {
  /* Root (max) with two min children: {3, 5} and {2, 9}; value 3 from child 0, one cutoff. */
  datamunge_algorithms_GameNode nodes[7];
  memset(nodes, 0, sizeof nodes);
  nodes[0].first_child = 1;
  nodes[0].child_count = 2;
  nodes[1].first_child = 3;
  nodes[1].child_count = 2;
  nodes[2].first_child = 5;
  nodes[2].child_count = 2;
  const double leaves[4] = {3, 5, 2, 9};
  for (int i = 0; i < 4; ++i) {
    nodes[3 + i].leaf = true;
    nodes[3 + i].value = leaves[i];
  }
  datamunge_algorithms_GameTree tree = {nodes, 7};
  datamunge_algorithms_GameResult r;
  CHECK_OK(datamunge_algorithms_minimax(&tree, true, &r));
  CHECK(r.value == 3 && r.leaves_evaluated == 4 && r.nodes_visited == 7 && r.best_child == 0);
  CHECK_OK(datamunge_algorithms_alpha_beta(&tree, true, -INFINITY, INFINITY, &r));
  CHECK(r.value == 3 && r.leaves_evaluated == 3 && r.cutoffs == 1 && r.best_child == 0);
  CHECK_OK(datamunge_algorithms_alpha_beta(&tree, true, 3, INFINITY, &r));
  CHECK(r.best_child == -1);

  datamunge_algorithms_GameTree ordered;
  CHECK_OK(datamunge_algorithms_order_moves(&tree, true, DATAMUNGE_ALGORITHMS_MOVE_ORDER_WORST_FIRST, &ordered));
  const datamunge_algorithms_GameNode* root = &ordered.nodes[0];
  const datamunge_algorithms_GameNode* first = &ordered.nodes[root->first_child];
  CHECK(ordered.count == 7 && ordered.nodes[first->first_child].value == 9); /* {9, 2} first, then {5, 3} */
  CHECK_OK(datamunge_algorithms_alpha_beta(&ordered, true, -INFINITY, INFINITY, &r));
  CHECK(r.value == 3 && r.leaves_evaluated == 4 && r.best_child == 1);
  datamunge_algorithms_GameTree_free(&ordered);
  datamunge_algorithms_GameTree empty = {NULL, 0};
  CHECK_STATUS(datamunge_algorithms_minimax(&empty, true, &r), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_algorithms_GameTree rt;
  CHECK_OK(datamunge_algorithms_random_game_tree(3, 4, 11, &rt));
  CHECK(rt.count == 1 + 4 + 16 + 64);
  int in_unit = 1, leaf_count = 0;
  for (size_t i = 0; i < rt.count; ++i)
    if (rt.nodes[i].leaf) {
      ++leaf_count;
      in_unit &= rt.nodes[i].value >= 0 && rt.nodes[i].value < 1 && rt.nodes[i].child_count == 0;
    }
  CHECK(in_unit && leaf_count == 64);
  datamunge_algorithms_GameTree_free(&rt);
  CHECK_STATUS(datamunge_algorithms_random_game_tree(-1, 2, 0, &rt), DATAMUNGE_INVALID_ARGUMENT);

  long long minimal = 0;
  CHECK_OK(datamunge_algorithms_minimal_tree_leaves(3, 4, &minimal));
  CHECK(minimal == 9 + 9 - 1);
  double bf = 0;
  CHECK_OK(datamunge_algorithms_alpha_beta_branching_factor(2, &bf));
  CHECK(fabs(bf - 1.618033988749895) < 1e-12); /* xi = 1/phi for b = 2 */

  char w = 0;
  CHECK_OK(datamunge_algorithms_tictactoe_winner(T("XXXOO...."), &w));
  CHECK(w == 'X');
  bool x = false;
  CHECK_OK(datamunge_algorithms_tictactoe_x_to_move(T("XO......."), &x));
  CHECK(x);
  CHECK_STATUS(datamunge_algorithms_tictactoe_winner(T("XXX"), &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_tictactoe_game_tree(T("XXX......"), &rt), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tictactoe::game_tree: impossible move counts");
  CHECK_OK(datamunge_algorithms_tictactoe_game_tree(T("........."), &rt));
  CHECK(rt.count == 549946);
  CHECK_OK(datamunge_algorithms_alpha_beta(&rt, true, -INFINITY, INFINITY, &r));
  CHECK(r.value == 0);
  datamunge_algorithms_GameTree_free(&rt);
  return check_finish();
}
