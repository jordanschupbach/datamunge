/** @file postman_sort_test.c
 *  @brief C tests for postman's sort (postman_sort.h). */
#include <datamunge/algorithms/postman_sort.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_PostmanOptions defaults = {10000000, 1000000, 32};
  uint32_t a[] = {3, 1, 2};
  datamunge_algorithms_PostmanTrace t;
  CHECK_OK(datamunge_algorithms_postman_sort_trace(a, 3, defaults, &t));
  CHECK(a[0] == 1 && a[1] == 2 && a[2] == 3);
  CHECK(t.node_count == 1 && t.nodes[0].insertion && t.run.nodes == 1 && t.run.radix_nodes == 0);
  datamunge_algorithms_PostmanTrace_free(&t);

  /* Cutoff 0 forces byte passes: {2,1} differ in byte 0, so 4 levels (24,16,8,0) then done. */
  datamunge_algorithms_PostmanOptions radix = {0, 0, 0};
  uint32_t b[] = {0x01000002u, 0x01000001u};
  CHECK_OK(datamunge_algorithms_postman_sort_trace(b, 2, radix, &t));
  CHECK(b[0] == 0x01000001u && b[1] == 0x01000002u);
  CHECK(t.node_count == 4 && t.nodes[0].shift == 24 && t.nodes[3].shift == 0 && !t.nodes[3].insertion);
  CHECK(t.nodes[0].counts[1] == 2 && t.nodes[0].offsets[2] == 2 && t.nodes[0].offsets[256] == 2);
  CHECK(t.run.prefix_steps == 4 * 256 && t.run.key_scans == 8 && t.run.distributions == 8 && t.run.copybacks == 8);
  CHECK(t.run.operations == 4 * 256 + 24);
  datamunge_algorithms_PostmanTrace_free(&t);

  /* Equal keys reach shift -8 and use the fallback. */
  uint32_t c[] = {5, 5};
  CHECK_OK(datamunge_algorithms_postman_sort_trace(c, 2, radix, &t));
  CHECK(t.node_count == 5 && t.nodes[4].shift == -8 && t.nodes[4].insertion);
  datamunge_algorithms_PostmanTrace_free(&t);

  uint32_t d[] = {2, 1};
  CHECK_STATUS(datamunge_algorithms_postman_sort(d, 2, (datamunge_algorithms_PostmanOptions){1, 0, 32}, NULL),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "postman work cap");
  CHECK_STATUS(datamunge_algorithms_postman_sort_trace(d, 2, (datamunge_algorithms_PostmanOptions){0, 513, 0}, &t),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "postman history cap");
  CHECK(t.nodes == NULL);

  uint32_t* keys = NULL;
  CHECK_OK(datamunge_algorithms_postman_uniform_keys(2, 22, 0, &keys));
  CHECK(keys != NULL);
  datamunge_free(keys);
  CHECK_STATUS(datamunge_algorithms_postman_uniform_keys(5, 22, 4, &keys), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "postman fixture count");
  /* std::mt19937_64 with the default seed 5489 yields 14514284786278117030 first. */
  CHECK_OK(datamunge_algorithms_postman_uniform_keys(1, 5489, 0, &keys));
  CHECK(keys[0] == (uint32_t)14514284786278117030ull);
  datamunge_free(keys);
  return check_finish();
}
