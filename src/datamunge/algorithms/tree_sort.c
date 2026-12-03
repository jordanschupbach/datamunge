/** @file tree_sort.c
 *  @brief BST insertion with comparison accounting and an iterative in-order walk. */
#include <datamunge/algorithms/tree_sort.h>
#include <datamunge/base/alloc.h>
#include <string.h>

void datamunge_algorithms_TreeSortWork_free(datamunge_algorithms_TreeSortWork* w) {
  if (!w) return;
  datamunge_free(w->values);
  datamunge_free(w->left);
  datamunge_free(w->right);
  datamunge_free(w->depth);
  datamunge_free(w->inorder);
  datamunge_free(w->sorted);
  memset(w, 0, sizeof *w);
}

datamunge_status datamunge_algorithms_tree_sort_work(const int* input, size_t n, size_t cap,
                                                     datamunge_algorithms_TreeSortWork* out) {
  memset(out, 0, sizeof *out);
  if (n > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tree_sort: key limit");
  datamunge_algorithms_TreeSortWork r;
  memset(&r, 0, sizeof r);
  r.size = n;
  size_t* stack = NULL;
  if (n) {
    r.values = (int*)datamunge_alloc(n * sizeof(int));
    r.left = (int*)datamunge_alloc(n * sizeof(int));
    r.right = (int*)datamunge_alloc(n * sizeof(int));
    r.depth = (size_t*)datamunge_calloc(n, sizeof(size_t));
    r.inorder = (size_t*)datamunge_alloc(n * sizeof(size_t));
    r.sorted = (int*)datamunge_alloc(n * sizeof(int));
    stack = (size_t*)datamunge_alloc(n * sizeof(size_t));
    if (!r.values || !r.left || !r.right || !r.depth || !r.inorder || !r.sorted || !stack) {
      datamunge_free(stack);
      datamunge_algorithms_TreeSortWork_free(&r);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    }
    memcpy(r.values, input, n * sizeof(int));
    for (size_t i = 0; i < n; ++i) r.left[i] = r.right[i] = -1;
  }
  for (size_t i = 1; i < n; ++i) {
    size_t u = 0;
    for (;;) {
      if (r.comparisons == cap) {
        datamunge_free(stack);
        datamunge_algorithms_TreeSortWork_free(&r);
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tree_sort: comparison limit");
      }
      ++r.comparisons;
      int left = input[i] < input[u];
      int child = left ? r.left[u] : r.right[u];
      if (child < 0) {
        if (left)
          r.left[u] = (int)i;
        else
          r.right[u] = (int)i;
        r.depth[i] = r.depth[u] + 1;
        break;
      }
      u = (size_t)child;
    }
  }
  size_t top = 0, emitted = 0;
  long u = n ? 0 : -1;
  while (u >= 0 || top) {
    while (u >= 0) {
      stack[top++] = (size_t)u;
      u = r.left[u];
    }
    size_t v = stack[--top];
    r.inorder[emitted] = v;
    r.sorted[emitted++] = r.values[v];
    u = r.right[v];
  }
  datamunge_free(stack);
  *out = r;
  return DATAMUNGE_OK;
}
