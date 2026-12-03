/* C tests for datamunge/algorithms/bloom_filter.h. */
#include "../check.h"

#include <datamunge/algorithms/bloom_filter.h>
#include <datamunge/base/alloc.h>

int main(void) {
  datamunge_algorithms_BloomFilter* f = NULL;
  CHECK_STATUS(datamunge_algorithms_BloomFilter_create(0, 3, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Bloom dimensions must be positive");
  CHECK(f == NULL);
  CHECK_STATUS(datamunge_algorithms_BloomFilter_create(8, -1, &f), DATAMUNGE_INVALID_ARGUMENT);

  CHECK_OK(datamunge_algorithms_BloomFilter_create(65, 3, &f));
  CHECK(datamunge_algorithms_BloomFilter_num_bits(f) == 65);
  CHECK(datamunge_algorithms_BloomFilter_num_hashes(f) == 3);
  CHECK(datamunge_algorithms_BloomFilter_storage_bytes(f) == 16);
  CHECK(datamunge_algorithms_BloomFilter_num_set_bits(f) == 0);
  CHECK(datamunge_algorithms_BloomFilter_fill_ratio(f) == 0.0);
  CHECK(!datamunge_algorithms_BloomFilter_maybe_contains(f, 7));
  datamunge_algorithms_BloomFilter_add(f, 7);
  datamunge_algorithms_BloomFilter_add(f, 7);
  CHECK(datamunge_algorithms_BloomFilter_maybe_contains(f, 7));
  int pos[3];
  datamunge_algorithms_BloomFilter_probe_positions(f, 7, pos);
  size_t distinct = 1 + (pos[1] != pos[0]) + (pos[2] != pos[0] && pos[2] != pos[1]);
  CHECK(datamunge_algorithms_BloomFilter_num_set_bits(f) == distinct);
  for (int i = 0; i < 3; ++i) {
    bool set = false;
    CHECK(pos[i] >= 0 && pos[i] < 65);
    CHECK_OK(datamunge_algorithms_BloomFilter_bit_is_set(f, pos[i], &set));
    CHECK(set);
  }
  bool set;
  CHECK_STATUS(datamunge_algorithms_BloomFilter_bit_is_set(f, 65, &set), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "Bloom bit position out of range");
  CHECK_STATUS(datamunge_algorithms_BloomFilter_bit_is_set(f, -1, &set), DATAMUNGE_OUT_OF_RANGE);

  datamunge_algorithms_BloomFilter* g = NULL;
  CHECK_OK(datamunge_algorithms_BloomFilter_clone(f, &g));
  datamunge_algorithms_BloomFilter_add(g, 123456789);
  CHECK(datamunge_algorithms_BloomFilter_num_set_bits(g) >= datamunge_algorithms_BloomFilter_num_set_bits(f));
  CHECK(datamunge_algorithms_BloomFilter_maybe_contains(g, 7));
  datamunge_algorithms_BloomFilter_free(g);
  datamunge_algorithms_BloomFilter_free(f);
  datamunge_algorithms_BloomFilter_free(NULL);

  /* One bit: every probe hits position 0. */
  CHECK_OK(datamunge_algorithms_BloomFilter_create(1, 3, &f));
  datamunge_algorithms_BloomFilter_probe_positions(f, 42, pos);
  CHECK(pos[0] == 0 && pos[1] == 0 && pos[2] == 0);
  datamunge_algorithms_BloomFilter_add(f, 42);
  CHECK(datamunge_algorithms_BloomFilter_fill_ratio(f) == 1.0);
  datamunge_algorithms_BloomFilter_free(f);

  /* No false negatives. */
  CHECK_OK(datamunge_algorithms_BloomFilter_create(8000, 6, &f));
  CHECK(datamunge_algorithms_BloomFilter_storage_bytes(f) == 1000);
  for (uint64_t k = 0; k < 1000; ++k) datamunge_algorithms_BloomFilter_add(f, k * 7919u);
  int all = 1;
  for (uint64_t k = 0; k < 1000; ++k) all &= datamunge_algorithms_BloomFilter_maybe_contains(f, k * 7919u);
  CHECK(all);
  double rate = -1;
  CHECK_OK(datamunge_algorithms_BloomFilter_expected_false_positive_rate(f, 1000, &rate));
  CHECK_NEAR(rate, 0.021577, 5e-7);
  CHECK_OK(datamunge_algorithms_BloomFilter_expected_false_positive_rate(f, 0, &rate));
  CHECK(rate == 0.0);
  CHECK_STATUS(datamunge_algorithms_BloomFilter_expected_false_positive_rate(f, -1, &rate), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Bloom insertion count must be nonnegative");
  datamunge_algorithms_BloomFilter_free(f);

  int k = 0;
  CHECK_OK(datamunge_algorithms_BloomFilter_optimal_num_hashes(8000, 1000, &k));
  CHECK(k == 6);
  CHECK_OK(datamunge_algorithms_BloomFilter_optimal_num_hashes(10, 0, &k));
  CHECK(k == 1);
  CHECK_OK(datamunge_algorithms_BloomFilter_optimal_num_hashes(1, 1000, &k));
  CHECK(k == 1);
  CHECK_STATUS(datamunge_algorithms_BloomFilter_optimal_num_hashes(0, 1, &k), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Bloom sizing requires m>0 and n>=0");

  CHECK(datamunge_algorithms_bloom_hash64(datamunge_text_of("")) == 14695981039346656037ull);
  CHECK(datamunge_algorithms_bloom_hash64(datamunge_text_of("hello")) == 0xa430d84680aabd0bull);
  CHECK(datamunge_algorithms_bloom_hash64(datamunge_text_n("a\0b", 3)) != datamunge_algorithms_bloom_hash64(datamunge_text_n("a", 1)));
  return check_finish();
}
