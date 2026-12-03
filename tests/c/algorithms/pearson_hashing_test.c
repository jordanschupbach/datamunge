/** @file pearson_hashing_test.c
 *  @brief C tests for Pearson hashing (pearson_hashing.h). */
#include <datamunge/algorithms/pearson_hashing.h>
#include <string.h>

#include "../check.h"

int main(void) {
  const uint8_t* d = datamunge_algorithms_pearson_default_table();
  CHECK(d[0] == 98 && d[255] == 239);
  uint8_t h = 1;
  CHECK_OK(datamunge_algorithms_pearson_hash("", 0, NULL, &h));
  CHECK(h == 0);
  CHECK_OK(datamunge_algorithms_pearson_hash("a", 1, NULL, &h));
  CHECK(h == d[97]);
  CHECK_OK(datamunge_algorithms_pearson_hash("ab", 2, d, &h));
  CHECK(h == d[d[97] ^ 98]);

  /* Identity table: the hash is the XOR of all bytes. */
  uint8_t id[256];
  for (int i = 0; i < 256; ++i) id[i] = (uint8_t)i;
  CHECK_OK(datamunge_algorithms_pearson_hash("\x01\x02\x04", 3, id, &h));
  CHECK(h == 7);

  datamunge_algorithms_PearsonTrace t;
  CHECK_OK(datamunge_algorithms_pearson_hash_trace("hash", 4, NULL, 0, &t));
  CHECK(t.step_count == 4 && t.steps[0].byte == 'h' && t.steps[0].before == 0 && t.steps[3].after == t.hash);
  CHECK(t.steps[1].table_index == (uint8_t)(t.steps[0].after ^ 'a'));
  datamunge_algorithms_PearsonTrace_free(&t);
  CHECK(t.steps == NULL);
  CHECK_STATUS(datamunge_algorithms_pearson_hash_trace("hash", 4, NULL, 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Pearson history cap");

  uint64_t w = 1;
  CHECK_OK(datamunge_algorithms_pearson_hash_wide("", 0, 8, NULL, &w));
  CHECK(w == 0);
  CHECK_OK(datamunge_algorithms_pearson_hash_wide("ab", 2, 2, NULL, &w));
  uint8_t lane0;
  CHECK_OK(datamunge_algorithms_pearson_hash("ab", 2, NULL, &lane0));
  CHECK((w >> 8) == lane0 && (w & 0xff) == d[d[98] ^ 98]);
  CHECK_STATUS(datamunge_algorithms_pearson_hash_wide("a", 1, 9, NULL, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Pearson width must be in [1,8]");

  id[5] = 4;
  CHECK_STATUS(datamunge_algorithms_pearson_hash("a", 1, id, &h), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Pearson table must be a permutation");
  CHECK_STATUS(datamunge_algorithms_pearson_hash_wide("a", 1, 0, id, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Pearson table must be a permutation");
  return check_finish();
}
