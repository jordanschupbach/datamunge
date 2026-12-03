/* C tests for datamunge/algorithms/addition_chain.h. */
#include <datamunge/algorithms/addition_chain.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  uint64_t* c = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_binary_chain(13, &c, &n));
  CHECK(n == 6);
  {
    const uint64_t want[6] = {1, 2, 3, 6, 12, 13};
    for (size_t i = 0; i < 6 && i < n; ++i) CHECK(c[i] == want[i]);
  }
  CHECK(datamunge_algorithms_is_addition_chain(c, n));
  datamunge_free(c);

  CHECK_OK(datamunge_algorithms_binary_chain(15, &c, &n));
  CHECK(n == 7); /* 1 2 3 6 7 14 15 */
  datamunge_free(c);

  CHECK_OK(datamunge_algorithms_window_chain(UINT64_MAX, 4, &c, &n));
  CHECK(datamunge_algorithms_is_addition_chain(c, n));
  CHECK(c[n - 1] == UINT64_MAX);
  {
    uint64_t r = 0, expect = 1, b = 3, m = 1000003;
    /* 3^(2^64-1) mod m by square-and-multiply. */
    for (int bit = 0; bit < 64; ++bit) {
      expect = (uint64_t)((expect * (b % m)) % m);
      b = (b % m) * (b % m) % m;
    }
    CHECK_OK(datamunge_algorithms_mod_pow_chain(3, c, n, m, &r));
    CHECK(r == expect);
  }
  datamunge_free(c);

  {
    const uint64_t bad[3] = {1, 2, 5};
    const uint64_t good[4] = {1, 2, 4, 5};
    datamunge_algorithms_ChainStep* st = NULL;
    size_t ns = 0;
    uint64_t r = 0;
    CHECK(!datamunge_algorithms_is_addition_chain(bad, 3));
    CHECK(!datamunge_algorithms_is_addition_chain(bad, 0));
    CHECK_STATUS(datamunge_algorithms_chain_steps(bad, 3, &st, &ns), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "chain_steps: not an addition chain");
    CHECK_OK(datamunge_algorithms_chain_steps(good, 4, &st, &ns));
    CHECK(ns == 3 && st[0].i == 0 && st[0].j == 0 && st[1].i == 1 && st[1].j == 1 && st[2].i == 2 && st[2].j == 0);
    datamunge_free(st);
    CHECK_OK(datamunge_algorithms_mod_pow_chain(2, good, 4, 1000, &r));
    CHECK(r == 32);
    CHECK_OK(datamunge_algorithms_mod_pow_chain(2, good, 4, 1, &r));
    CHECK(r == 0);
    CHECK_STATUS(datamunge_algorithms_mod_pow_chain(2, good, 4, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "mod_pow_chain: modulus must be positive");
  }
  {
    int lb = 0;
    CHECK_OK(datamunge_algorithms_chain_lower_bound(15, &lb));
    CHECK(lb == 5);
    CHECK_OK(datamunge_algorithms_chain_lower_bound(16, &lb));
    CHECK(lb == 4);
    CHECK_STATUS(datamunge_algorithms_chain_lower_bound(0, &lb), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "chain_lower_bound: e must be at least 1");
  }
  CHECK_STATUS(datamunge_algorithms_window_chain(0, 2, &c, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "window_chain: e must be at least 1");
  CHECK_STATUS(datamunge_algorithms_window_chain(5, 17, &c, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "window_chain: k must be in [1, 16]");
  return check_finish();
}
