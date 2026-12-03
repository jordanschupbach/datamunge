/// @file tree_sort.cpp
/// @brief C++ wrapper over the C tree sort (tree_sort.h).
#include <datamunge/algorithms/tree_sort.h>
#include <datamunge/algorithms/tree_sort.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
/// @brief Implement the checked canonical tree_sort_work producer; contracts are declared in the matching header.
TreeSortWork tree_sort_work(const std::vector<int>& input, std::size_t cap) {
  datamunge_algorithms_TreeSortWork c{};
  base::check(datamunge_algorithms_tree_sort_work(input.data(), input.size(), cap, &c));
  struct Free {
    datamunge_algorithms_TreeSortWork* p;
    ~Free() { datamunge_algorithms_TreeSortWork_free(p); }
  } guard{&c};
  const std::size_t n = c.size;
  TreeSortWork      r;
  r.values.assign(c.values, c.values + n);
  r.left.assign(c.left, c.left + n);
  r.right.assign(c.right, c.right + n);
  r.depth.assign(c.depth, c.depth + n);
  r.inorder.assign(c.inorder, c.inorder + n);
  r.sorted.assign(c.sorted, c.sorted + n);
  r.comparisons = c.comparisons;
  return r;
}
/// @brief Implement the checked canonical tree_sort producer; contracts are declared in the matching header.
std::vector<int> tree_sort(std::vector<int> a) {
  return tree_sort_work(a).sorted;
}
} // namespace datamunge::algorithms
