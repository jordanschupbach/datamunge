/** @file sha_types_test.c
 *  @brief The C SHA option defaults and avalanche-summary release. */
#include <datamunge/algorithms/sha_types.h>
#include <datamunge/base/alloc.h>
#include <string.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_SHAOptions o = datamunge_algorithms_SHAOptions_default();
  CHECK(o.max_bytes == 1000000);
  CHECK(o.max_trace_entries == 1000000);

  datamunge_algorithms_HashAvalanche a;
  memset(&a, 0, sizeof a);
  datamunge_algorithms_HashAvalanche_free(&a); /* empty summary */
  datamunge_algorithms_HashAvalanche_free(NULL);
  a.baseline_hex = (char*)datamunge_alloc(3);
  a.changed_bits = (size_t*)datamunge_alloc(4 * sizeof(size_t));
  a.changed_bits_size = 4;
  a.histogram = (size_t*)datamunge_alloc(9 * sizeof(size_t));
  a.histogram_size = 9;
  a.mean = 2.5;
  a.hash_calls = 5;
  a.compression_blocks = 5;
  CHECK(a.baseline_hex && a.changed_bits && a.histogram);
  datamunge_algorithms_HashAvalanche_free(&a);
  CHECK(a.baseline_hex == NULL && a.changed_bits == NULL && a.histogram == NULL);
  CHECK(a.changed_bits_size == 0 && a.histogram_size == 0 && a.mean == 0.0 && a.hash_calls == 0);
  return check_finish();
}
