/** @file string_metrics_test.c
 *  @brief C tests for the Hamming distance. */
#include <datamunge/algorithms/string_metrics.h>
#include <string.h>
#include "../check.h"

static datamunge_text T(const char* s) {
  datamunge_text t = {s, strlen(s)};
  return t;
}

int main(void) {
  size_t d = 99;
  CHECK_OK(datamunge_algorithms_hamming_distance(T("karolin"), T("kathrin"), &d));
  CHECK(d == 3);
  CHECK_OK(datamunge_algorithms_hamming_distance(T(""), T(""), &d));
  CHECK(d == 0);
  datamunge_text a = {"a\0b", 3}, b = {"a\0c", 3};
  CHECK_OK(datamunge_algorithms_hamming_distance(a, b, &d));
  CHECK(d == 1);
  CHECK_OK(datamunge_algorithms_hamming_distance(T("1011101"), T("1001001"), &d));
  CHECK(d == 2);
  d = 7;
  CHECK_STATUS(datamunge_algorithms_hamming_distance(T("ab"), T("abc"), &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hamming_distance: strings must have equal length");
  CHECK(d == 7);
  return check_finish();
}
