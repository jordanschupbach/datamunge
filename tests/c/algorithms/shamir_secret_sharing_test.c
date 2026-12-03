/** @file shamir_secret_sharing_test.c
 *  @brief The C Shamir API: round trips, histories, work counts, completion and errors. */
#include <datamunge/algorithms/shamir_secret_sharing.h>

#include "../check.h"

int main(void) {
  /* P(x) = 1234 + 166 x + 94 x^2 mod 1613 (Wikipedia's example). */
  const uint64_t c[2] = {166, 94};
  datamunge_algorithms_ShamirSplitRun s;
  CHECK_OK(datamunge_algorithms_shamir_split_run(1234, 6, c, 2, 1613, NULL, true, &s));
  CHECK(s.share_count == 6 && s.modular_products == 24 && s.step_count == 12 && s.coefficient_count == 2);
  const uint64_t expect[6] = {1494, 329, 965, 176, 1188, 775};
  for (size_t i = 0; i < 6; ++i) CHECK(s.shares[i].x == i + 1 && s.shares[i].y == expect[i]);
  CHECK(s.steps[1].degree == 2 && s.steps[1].power == 1 && s.steps[1].after == 1494);

  datamunge_algorithms_ShamirCombineRun r;
  CHECK_OK(datamunge_algorithms_shamir_combine_run(s.shares + 1, 3, 1613, NULL, true, &r));
  CHECK(r.secret == 1234 && r.term_count == 3 && r.terms[2].partial == 1234);
  CHECK(r.inverse_products > 0 && r.modular_products == r.inverse_products + 3 * (4 + 2));
  datamunge_algorithms_ShamirCombineRun_free(&r);
  CHECK(r.terms == NULL);
  CHECK_OK(datamunge_algorithms_shamir_combine_run(s.shares, 6, 1613, NULL, false, &r));
  CHECK(r.secret == 1234 && r.term_count == 0);

  /* Completion: with candidate = true secret the coefficients come back. */
  uint64_t a[2];
  CHECK_OK(datamunge_algorithms_shamir_quadratic_completion(s.shares, 2, 1234, 1613, a));
  CHECK(a[0] == 166 && a[1] == 94);
  CHECK_STATUS(datamunge_algorithms_shamir_quadratic_completion(s.shares, 3, 1234, 1613, a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Shamir completion: two observations and field candidate required");
  datamunge_algorithms_ShamirSplitRun_free(&s);

  /* Errors. */
  CHECK_STATUS(datamunge_algorithms_shamir_split_run(1, 2, c, 2, 1613, NULL, false, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Shamir: prime/threshold/secret");
  CHECK_STATUS(datamunge_algorithms_shamir_split_run(1, 5, c, 2, 1611, NULL, false, &s), DATAMUNGE_INVALID_ARGUMENT);
  const uint64_t bad[1] = {1613};
  CHECK_STATUS(datamunge_algorithms_shamir_split_run(1, 5, bad, 1, 1613, NULL, false, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Shamir: coefficient outside field");
  datamunge_algorithms_ShamirOptions o = datamunge_algorithms_ShamirOptions_default();
  CHECK(o.max_coefficients == 1024 && o.max_products == 20000000);
  o.max_products = 10;
  CHECK_STATUS(datamunge_algorithms_shamir_split_run(1, 6, c, 2, 1613, &o, false, &s), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Shamir: capacity/policy");
  CHECK(s.shares == NULL);

  const datamunge_algorithms_SecretShare dup[2] = {{1, 5}, {1, 6}};
  CHECK_STATUS(datamunge_algorithms_shamir_combine_run(dup, 2, 1613, NULL, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Shamir: invalid/duplicate field observation");
  CHECK_STATUS(datamunge_algorithms_shamir_combine_run(dup, 0, 1613, NULL, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Shamir: prime and nonempty observations required");
  const datamunge_algorithms_SecretShare zero[1] = {{0, 5}};
  CHECK_STATUS(datamunge_algorithms_shamir_combine_run(zero, 1, 1613, NULL, false, &r), DATAMUNGE_INVALID_ARGUMENT);

  /* Many distinct shares exercise the duplicate set. */
  datamunge_algorithms_ShamirSplitRun big;
  CHECK_OK(datamunge_algorithms_shamir_split_run(7, 500, c, 2, 1000000007, NULL, false, &big));
  CHECK_OK(datamunge_algorithms_shamir_combine_run(big.shares, 500, 1000000007, NULL, false, &r));
  CHECK(r.secret == 7);
  datamunge_algorithms_ShamirSplitRun_free(&big);
  datamunge_algorithms_ShamirSplitRun_free(NULL);
  datamunge_algorithms_ShamirCombineRun_free(NULL);
  return check_finish();
}
