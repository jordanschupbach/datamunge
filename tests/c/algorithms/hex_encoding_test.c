/* C tests for datamunge/algorithms/hex_encoding.h */
#include "../check.h"
#include <datamunge/algorithms/hex_encoding.h>
#include <datamunge/base/alloc.h>

int main(void) {
  char* s = NULL;
  char buf[8] = {'x', 'x', 'x', 'x', 'x', 'x', 'x', 'x'};
  datamunge_text t = {"\0\x80\xff", 3};
  datamunge_text e = {"", 0};
  CHECK_OK(datamunge_algorithms_to_hex(t, &s));
  CHECK_STR(s, "0080ff");
  datamunge_free(s);
  CHECK_OK(datamunge_algorithms_to_hex(e, &s));
  CHECK_STR(s, "");
  datamunge_free(s);
  datamunge_algorithms_to_hex_into(t, buf);
  CHECK(memcmp(buf, "0080ffxx", 8) == 0);
  {
    datamunge_text big = {"", datamunge_algorithms_to_hex_max_bytes() + 1};
    s = NULL;
    CHECK_STATUS(datamunge_algorithms_to_hex(big, &s), DATAMUNGE_LENGTH_ERROR);
    CHECK_STR(datamunge_last_error(), "to_hex: encoded size exceeds string capacity");
    CHECK(s == NULL);
  }
  {
    datamunge_text abc = {"Az\n", 3};
    CHECK_OK(datamunge_algorithms_to_hex(abc, &s));
    CHECK_STR(s, "417a0a");
    datamunge_free(s);
  }
  return check_finish();
}
