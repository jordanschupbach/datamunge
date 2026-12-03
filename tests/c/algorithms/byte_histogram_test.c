/* C tests for datamunge/algorithms/byte_histogram.h. */
#include "../check.h"

#include <datamunge/algorithms/byte_histogram.h>

int main(void) {
  size_t h[256];
  CHECK_OK(datamunge_algorithms_byte_histogram(datamunge_text_n("\0\x10\xff", 3), 16, h));
  CHECK(h[0] == 1 && h[1] == 1 && h[15] == 1 && h[2] == 0);
  CHECK_OK(datamunge_algorithms_byte_histogram(datamunge_text_of("aab"), 256, h));
  CHECK(h['a'] == 2 && h['b'] == 1 && h[0] == 0);
  CHECK_OK(datamunge_algorithms_byte_histogram(datamunge_text_of("xyz"), 1, h));
  CHECK(h[0] == 3);
  CHECK_OK(datamunge_algorithms_byte_histogram(datamunge_text_n(NULL, 0), 2, h));
  CHECK(h[0] == 0 && h[1] == 0);
  CHECK_STATUS(datamunge_algorithms_byte_histogram(datamunge_text_of("a"), 3, h), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "byte_histogram: bins must divide 256");
  CHECK_STATUS(datamunge_algorithms_byte_histogram(datamunge_text_of("a"), 0, h), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_byte_histogram(datamunge_text_of("a"), 512, h), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
