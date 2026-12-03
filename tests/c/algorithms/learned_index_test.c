/** @file learned_index_test.c
 *  @brief C tests for the learned lower-bound index. */
#include <datamunge/algorithms/learned_index.h>
#include <datamunge/base/alloc.h>
#include "../check.h"

/** @brief Plain lower bound. */
static size_t naive(const int32_t* k, size_t n, int32_t key) {
  size_t i = 0;
  while (i < n && k[i] < key) ++i;
  return i;
}

int main(void) {
  const int32_t keys[] = {1, 1, 4, 8};
  datamunge_algorithms_LearnedIndex idx;
  CHECK_OK(datamunge_algorithms_LearnedIndex_create(keys, 4, 4, &idx));
  CHECK(idx.segment_count == 2 && idx.size == 4);
  CHECK(datamunge_algorithms_learned_index_lower_bound(&idx, 4) == 2);
  for (int32_t q = -3; q <= 12; ++q) {
    size_t lo, hi;
    datamunge_algorithms_learned_index_rank_bounds(&idx, q, &lo, &hi);
    const size_t r = naive(keys, 4, q);
    CHECK(lo <= r && r <= hi && hi <= 4);
    CHECK(datamunge_algorithms_learned_index_lower_bound(&idx, q) == r);
  }
  for (size_t s = 0; s < idx.segment_count; ++s)
    CHECK(idx.segments[s].min_error <= 0 && idx.segments[s].max_error >= 0);
  datamunge_algorithms_LearnedIndex_free(&idx);
  CHECK(idx.keys == NULL);
  datamunge_algorithms_LearnedIndex_free(NULL);

  int32_t wide[200];
  for (int i = 0; i < 200; ++i) wide[i] = i * i - 5000;
  datamunge_algorithms_LearnedIndexSegment* segs = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_algorithms_learned_index_fit(wide, 200, 1000, &segs, &count));
  const datamunge_algorithms_LearnedIndex view = {wide, 200, 1000, segs, count};
  CHECK(count == (size_t)((199 * 199) / 1000 + 1));
  for (int32_t q = -6000; q <= 40000; q += 37) CHECK(datamunge_algorithms_learned_index_lower_bound(&view, q) == naive(wide, 200, q));
  datamunge_free(segs);

  const int32_t unsorted[] = {2, 1};
  CHECK_STATUS(datamunge_algorithms_learned_index_fit(unsorted, 2, 1, &segs, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LearnedIndex requires sorted keys and positive width");
  CHECK_STATUS(datamunge_algorithms_learned_index_fit(keys, 4, 0, &segs, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_learned_index_fit(NULL, 0, 1, &segs, &count), DATAMUNGE_INVALID_ARGUMENT);
  const int32_t extreme[] = {INT32_MIN, INT32_MAX};
  CHECK_STATUS(datamunge_algorithms_learned_index_fit(extreme, 2, 1, &segs, &count), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "LearnedIndex interval count exceeds one million");
  CHECK(segs == NULL);
  return check_finish();
}
