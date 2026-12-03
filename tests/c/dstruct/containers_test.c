/** @file containers_test.c
 *  @brief The C dstruct containers: plain-byte elements, sorted kernels, disjoint sets, BST, Fenwick. */
#include <datamunge/dstruct/containers.h>

#include "../check.h"

static const datamunge_dstruct_ElementType int_type = {.size = sizeof(int), .align = _Alignof(int)};

static datamunge_status int_less(const void* a, const void* b, int* result, void* context) {
  (void)context;
  *result = *(const int*)a < *(const int*)b;
  return DATAMUNGE_OK;
}

static void dynamic_array(void) {
  datamunge_dstruct_DynamicArray* a = NULL;
  CHECK_OK(datamunge_dstruct_DynamicArray_create(&int_type, &a));
  for (int i = 0; i < 10; ++i) CHECK_OK(datamunge_dstruct_DynamicArray_push_back(a, &i));
  CHECK(datamunge_dstruct_DynamicArray_size(a) == 10);
  void* at = NULL;
  CHECK_OK(datamunge_dstruct_DynamicArray_at(a, 7, &at));
  CHECK(*(int*)at == 7);
  CHECK_STATUS(datamunge_dstruct_DynamicArray_at(a, 10, &at), DATAMUNGE_OUT_OF_RANGE);
  int last = -1;
  CHECK(datamunge_dstruct_DynamicArray_pop_back(a, &last) == 1 && last == 9);
  datamunge_dstruct_DynamicArray_free(a);
  datamunge_dstruct_DynamicArray_free(NULL);
}

static void sorted(void) {
  datamunge_dstruct_DynamicArray* a = NULL;
  CHECK_OK(datamunge_dstruct_DynamicArray_create(&int_type, &a));
  const int values[] = {5, 1, 4, 1, 3};
  for (size_t i = 0; i < 5; ++i) {
    int v = values[i], inserted = -1;
    CHECK_OK(datamunge_dstruct_sorted_insert(a, int_less, NULL, &v, &inserted));
  }
  const int* data = (const int*)datamunge_dstruct_DynamicArray_data(a);
  for (size_t i = 1; i < datamunge_dstruct_DynamicArray_size(a); ++i) CHECK(data[i - 1] <= data[i]);
  int probe = 4, found = 0;
  CHECK_OK(datamunge_dstruct_sorted_contains(a, int_less, NULL, &probe, &found));
  CHECK(found);
  probe = 2;
  CHECK_OK(datamunge_dstruct_sorted_contains(a, int_less, NULL, &probe, &found));
  CHECK(!found);
  datamunge_dstruct_DynamicArray_free(a);
}

static void disjoint_set(void) {
  datamunge_dstruct_DisjointSet* d = NULL;
  CHECK_OK(datamunge_dstruct_DisjointSet_create(6, &d));
  int merged = 0;
  CHECK_OK(datamunge_dstruct_DisjointSet_unite(d, 0, 1, &merged));
  CHECK(merged);
  CHECK_OK(datamunge_dstruct_DisjointSet_unite(d, 1, 2, &merged));
  CHECK_OK(datamunge_dstruct_DisjointSet_unite(d, 2, 0, &merged));
  CHECK(!merged);
  CHECK(datamunge_dstruct_DisjointSet_set_count(d) == 4);
  size_t r0 = 0, r2 = 1;
  CHECK_OK(datamunge_dstruct_DisjointSet_find(d, 0, &r0));
  CHECK_OK(datamunge_dstruct_DisjointSet_find(d, 2, &r2));
  CHECK(r0 == r2);
  CHECK_STATUS(datamunge_dstruct_DisjointSet_find(d, 6, &r0), DATAMUNGE_OUT_OF_RANGE);
  datamunge_dstruct_DisjointSet_free(d);
}

static void search_tree(void) {
  datamunge_dstruct_BinarySearchTree* t = NULL;
  CHECK_OK(datamunge_dstruct_BinarySearchTree_create(&int_type, int_less, NULL, &t));
  const int values[] = {8, 3, 10, 1, 6, 14, 3};
  int inserted = 0;
  for (size_t i = 0; i < 7; ++i) {
    int v = values[i];
    CHECK_OK(datamunge_dstruct_BinarySearchTree_insert(t, &v, &inserted));
  }
  CHECK(!inserted); /* the duplicate 3 */
  CHECK(datamunge_dstruct_BinarySearchTree_size(t) == 6);
  int probe = 6, found = 0;
  CHECK_OK(datamunge_dstruct_BinarySearchTree_contains(t, &probe, &found));
  CHECK(found);
  probe = 7;
  CHECK_OK(datamunge_dstruct_BinarySearchTree_contains(t, &probe, &found));
  CHECK(!found);
  datamunge_dstruct_BinarySearchTree_free(t);
}

static void fenwick(void) {
  datamunge_dstruct_FenwickTree_i64* t = NULL;
  CHECK_OK(datamunge_dstruct_FenwickTree_i64_create(8, &t));
  for (size_t i = 0; i < 8; ++i) CHECK_OK(datamunge_dstruct_FenwickTree_i64_add(t, i, (int64_t)i + 1));
  int64_t sum = 0;
  CHECK_OK(datamunge_dstruct_FenwickTree_i64_prefix_sum(t, 4, &sum));
  CHECK(sum == 1 + 2 + 3 + 4);
  datamunge_dstruct_FenwickTree_i64* c = NULL;
  CHECK_OK(datamunge_dstruct_FenwickTree_i64_copy(t, &c));
  CHECK_OK(datamunge_dstruct_FenwickTree_i64_add(c, 0, 100));
  CHECK_OK(datamunge_dstruct_FenwickTree_i64_prefix_sum(t, 8, &sum));
  CHECK(sum == 36);
  CHECK_OK(datamunge_dstruct_FenwickTree_i64_prefix_sum(c, 8, &sum));
  CHECK(sum == 136);
  datamunge_dstruct_FenwickTree_i64_free(t);
  datamunge_dstruct_FenwickTree_i64_free(c);
}

int main(void) {
  dynamic_array();
  sorted();
  disjoint_set();
  search_tree();
  fenwick();
  return check_finish();
}
