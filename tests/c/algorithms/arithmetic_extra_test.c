/** @file arithmetic_extra_test.c
 *  @brief C tests for addition chains. */
#include <datamunge/algorithms/arithmetic_extra.h>
#include <datamunge/base/alloc.h>
#include "../check.h"

static int valid_chain(const uint64_t* c, size_t n, uint64_t e) {
  if (n == 0 || c[0] != 1 || c[n - 1] != e) return 0;
  for (size_t k = 1; k < n; ++k) {
    int found = 0;
    for (size_t i = 0; i < k && !found; ++i)
      for (size_t j = i; j < k; ++j)
        if (c[i] + c[j] == c[k]) { found = 1; break; }
    if (!found) return 0;
  }
  return 1;
}

int main(void) {
  uint64_t* c = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_addition_chain(0, &c, &n));
  CHECK(n == 1 && c[0] == 1);
  datamunge_free(c);
  CHECK_OK(datamunge_algorithms_addition_chain(15, &c, &n));
  CHECK(n == 6); /* x^15 in 5 multiplications */
  CHECK(valid_chain(c, n, 15));
  datamunge_free(c);
  CHECK_OK(datamunge_algorithms_addition_chain(1024, &c, &n));
  CHECK(n == 11);
  CHECK(valid_chain(c, n, 1024));
  datamunge_free(c);
  for (uint64_t e = 2; e < 200; ++e) {
    CHECK_OK(datamunge_algorithms_addition_chain(e, &c, &n));
    CHECK(valid_chain(c, n, e));
    datamunge_free(c);
  }
  CHECK_OK(datamunge_algorithms_addition_chain(UINT64_MAX, &c, &n));
  CHECK(n == 127);
  CHECK(c[n - 1] == UINT64_MAX);
  datamunge_free(c);
  return check_finish();
}
