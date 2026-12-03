/* C tests for datamunge/algorithms/merge_sort.h. */
#include "../check.h"

#include <datamunge/algorithms/merge_sort.h>
#include <stdint.h>

int main(void) {
  size_t n = 0;
  const int64_t* demo = datamunge_algorithms_merge_sort_demo_values(&n);
  CHECK(n == 8);
  int64_t v[8];
  for (size_t i = 0; i < n; ++i) v[i] = demo[i];
  datamunge_algorithms_MergeSortWork w;
  CHECK_OK(datamunge_algorithms_merge_sort_i64(v, n, &w));
  const int64_t sorted[] = {1, 2, 2, 3, 4, 5, 6, 6};
  int same = 1;
  for (size_t i = 0; i < n; ++i) same &= v[i] == sorted[i];
  CHECK(same);
  CHECK(w.merges == 7 && w.scratch_writes == 24 && w.copy_writes == 24 && w.max_depth == 4);
  size_t bound = 0;
  CHECK_OK(datamunge_algorithms_merge_sort_comparison_bound(8, &bound));
  CHECK(bound == 17 && w.comparisons <= bound);
  CHECK_OK(datamunge_algorithms_merge_sort_comparison_bound(1, &bound));
  CHECK(bound == 0);
  CHECK_OK(datamunge_algorithms_merge_sort_comparison_bound(5, &bound));
  CHECK(bound == 8);
  CHECK_STATUS(datamunge_algorithms_merge_sort_comparison_bound(SIZE_MAX, &bound), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "merge-sort comparison bound");

  CHECK_OK(datamunge_algorithms_merge_sort_i64(NULL, 0, &w));
  CHECK(w.max_depth == 1 && w.merges == 0);

  /* Stability on duplicate keys. */
  size_t np = 0;
  const datamunge_algorithms_MergeSortPair* dp = datamunge_algorithms_merge_sort_demo_pairs(&np);
  datamunge_algorithms_MergeSortPair p[7];
  for (size_t i = 0; i < np; ++i) p[i] = dp[i];
  CHECK_OK(datamunge_algorithms_merge_sort_pairs(p, np, NULL));
  CHECK(p[0].first == 1 && p[0].second == 1 && p[1].second == 4 && p[2].second == 3 && p[6].second == 5);

  datamunge_algorithms_MergeSortTrace t;
  CHECK_OK(datamunge_algorithms_merge_sort_trace(demo, n, 0, &t));
  CHECK(t.item_count == 8 && t.input[3].tag == 3 && t.output[0].key == 1);
  CHECK(t.comparison_count == t.work.comparisons && t.write_count == 48 && t.merge_count == 7);
  CHECK(t.merges[6].lo == 0 && t.merges[6].hi == 8 && t.merges[6].past_write == 48);
  CHECK(t.captured_entries == 16 + t.comparison_count + t.write_count + t.merge_count);
  const size_t exact = t.captured_entries;
  datamunge_algorithms_MergeSortTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_merge_sort_trace(demo, n, exact - 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "merge-sort complete capture");
  CHECK_STATUS(datamunge_algorithms_merge_sort_trace(demo, n, 15, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "merge-sort endpoint capture");
  CHECK_OK(datamunge_algorithms_merge_sort_pairs_trace(dp, np, 0, &t));
  CHECK(t.output[0].key == 1 && t.output[0].tag == 1);
  datamunge_algorithms_MergeSortTrace_free(&t);
  return check_finish();
}
