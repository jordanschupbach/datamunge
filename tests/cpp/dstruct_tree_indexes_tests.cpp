#include <gtest/gtest.h>
#include <datamunge/dstruct/dstruct.hpp>
using namespace datamunge::dstruct;
TEST(TreeIndexes, BinarySearchTreeAndTrie) { BinarySearchTree<int> tree; EXPECT_TRUE(tree.insert(4)); EXPECT_TRUE(tree.insert(2)); EXPECT_TRUE(tree.insert(6)); EXPECT_FALSE(tree.insert(4)); EXPECT_TRUE(tree.erase(4)); EXPECT_TRUE(tree.contains(6)); Trie trie; trie.insert("tree"); EXPECT_TRUE(trie.contains("tree")); EXPECT_TRUE(trie.starts_with("tr")); EXPECT_FALSE(trie.contains("tr")); }
TEST(TreeIndexes, FenwickAndSegmentTree) { FenwickTree<int> fenwick(5); fenwick.add(0, 2); fenwick.add(3, 4); EXPECT_EQ(fenwick.range_sum(0, 4), 6); SegmentTree<int> segment(5); segment.set(0, 2); segment.set(3, 4); EXPECT_EQ(segment.query(0, 4), 6); }
// Regression: the former recursive insert read a moved-from value (unspecified argument order),
// so non-trivial keys such as strings all went left and lookups failed.
TEST(TreeIndexes, BinarySearchTreeOrdersNonTrivialKeys) {
  BinarySearchTree<std::string> tree;
  for (const char* word : {"m", "c", "x", "a", "e", "z"}) EXPECT_TRUE(tree.insert(word));
  EXPECT_FALSE(tree.insert("e"));
  for (const char* word : {"m", "c", "x", "a", "e", "z"}) EXPECT_TRUE(tree.contains(word));
  EXPECT_EQ(tree.minimum(), std::optional<std::string>("a"));
  EXPECT_TRUE(tree.erase("m"));
  EXPECT_FALSE(tree.contains("m"));
  EXPECT_TRUE(tree.contains("x"));
  EXPECT_EQ(tree.size(), 5u);
}
TEST(TreeIndexes, FenwickTreeCopiesAndGenericTypes) {
  FenwickTree<double> fenwick(4);
  fenwick.add(1, 0.5);
  auto copy = fenwick;
  copy.add(2, 1.0);
  EXPECT_DOUBLE_EQ(fenwick.prefix_sum(4), 0.5);
  EXPECT_DOUBLE_EQ(copy.prefix_sum(4), 1.5);
  FenwickTree<unsigned long long> counts(3);
  counts.add(0, 7);
  EXPECT_EQ(counts.range_sum(0, 1), 7u);
  EXPECT_THROW(fenwick.add(4, 1.0), std::out_of_range);
  EXPECT_THROW(fenwick.range_sum(3, 1), std::invalid_argument);
}
