/** @file tree_sort_test.c
 *  @brief The C tree sort: sorted output, tree layout, comparisons and limits. */
#include <datamunge/algorithms/tree_sort.h>
#include <stddef.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_TreeSortWork w;
  const int keys[] = {5, 3, 8, 3, 1};
  CHECK_OK(datamunge_algorithms_tree_sort_work(keys, 5, 1000, &w));
  const int sorted[] = {1, 3, 3, 5, 8};
  int ok = w.size == 5;
  for (size_t i = 0; i < 5; ++i) ok &= w.sorted[i] == sorted[i];
  CHECK(ok);
  /* 3 goes left of 5; the second 3 goes right of the first; 1 left of 3. */
  CHECK(w.left[0] == 1 && w.right[0] == 2 && w.right[1] == 3 && w.left[1] == 4);
  CHECK(w.depth[0] == 0 && w.depth[3] == 2 && w.depth[4] == 2);
  CHECK(w.inorder[0] == 4 && w.inorder[1] == 1 && w.inorder[2] == 3 && w.inorder[4] == 2);
  CHECK(w.comparisons == 1 + 1 + 2 + 2);
  datamunge_algorithms_TreeSortWork_free(&w);
  CHECK(w.sorted == NULL);

  /* Sorted input degenerates into a chain: n(n-1)/2 comparisons. */
  const int chain[] = {1, 2, 3, 4, 5, 6};
  CHECK_OK(datamunge_algorithms_tree_sort_work(chain, 6, 1000, &w));
  CHECK(w.comparisons == 15 && w.depth[5] == 5);
  datamunge_algorithms_TreeSortWork_free(&w);

  CHECK_OK(datamunge_algorithms_tree_sort_work(NULL, 0, 0, &w));
  CHECK(w.size == 0 && w.comparisons == 0);
  datamunge_algorithms_TreeSortWork_free(&w);
  datamunge_algorithms_TreeSortWork_free(NULL);

  CHECK_STATUS(datamunge_algorithms_tree_sort_work(chain, 6, 14, &w), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "tree_sort: comparison limit");
  CHECK_STATUS(datamunge_algorithms_tree_sort_work(chain, 1000001, 0, &w), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "tree_sort: key limit");
  return check_finish();
}
