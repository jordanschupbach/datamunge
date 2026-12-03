/* C tests for datamunge/stats/tree_structure.h (a stump evaluated by walking the nodes). */
#include <datamunge/stats/tree_structure.h>

#include "../check.h"

static double predict(const datamunge_stats_BinaryTreeNode* nodes, const double* x) {
  size_t i = 0;
  while (!nodes[i].leaf) i = x[nodes[i].feature] <= nodes[i].threshold ? nodes[i].left : nodes[i].right;
  return nodes[i].value;
}

int main(void) {
  double counts_left[2] = {3, 1}, counts_right[2] = {0, 4};
  const datamunge_stats_BinaryTreeNode nodes[3] = {
      {0, 1, 0.5, 1, 2, 0, 8, 1.0, 0.375, NULL, 0},
      {1, 0, 0.0, 0, 0, 1, 4, 0.0, 0.375, counts_left, 2},
      {1, 0, 0.0, 0, 0, 1, 4, 1.0, 0.0, counts_right, 2},
  };
  const double a[2] = {9.0, 0.5}, b[2] = {-9.0, 0.75};
  CHECK(predict(nodes, a) == 0.0);
  CHECK(predict(nodes, b) == 1.0);
  CHECK(nodes[1].samples + nodes[2].samples == nodes[0].samples);
  CHECK(nodes[2].class_counts[1] == 4 && nodes[2].class_count == 2);
  return check_finish();
}
