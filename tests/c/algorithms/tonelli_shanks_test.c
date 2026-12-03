/** @file tonelli_shanks_test.c
 *  @brief The C Tonelli-Shanks API: shortcuts, the general branch, histories and limits. */
#include <datamunge/algorithms/tonelli_shanks.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_TonelliRun r;
  /* 10 is a square mod 13 (6^2 = 36 = 10, 7^2 = 49 = 10); 13 = 1 (mod 4) uses the general branch. */
  CHECK_OK(datamunge_algorithms_tonelli_shanks_run(10, 13, NULL, true, &r));
  CHECK(r.result.exists && r.result.root == 6 && r.euler == 1);
  CHECK(r.odd_part == 3 && r.twos == 2 && r.nonresidue == 2 && r.nonresidue_tests == 1);
  CHECK(r.candidate_count == 1 && r.candidates[0].candidate == 2 && r.candidates[0].euler == 12);
  CHECK(r.step_count == r.refinements);
  for (size_t i = 0; i < r.step_count; ++i) {
    const datamunge_algorithms_TonelliStep* s = &r.steps[i];
    CHECK(s->square_count == s->i + 1 && r.squares[s->square_begin + s->square_count - 1] == 1);
  }
  datamunge_algorithms_TonelliRun_free(&r);
  CHECK(r.steps == NULL && r.squares == NULL);

  /* Without capture no history is kept. */
  CHECK_OK(datamunge_algorithms_tonelli_shanks_run(10, 13, NULL, false, &r));
  CHECK(r.candidate_count == 0 && r.step_count == 0 && r.refinements >= 1 && r.result.root == 6);
  datamunge_algorithms_TonelliRun_free(&r);

  /* p = 3 (mod 4) shortcut: 2 is a square mod 7 (3^2 = 9 = 2, 4^2 = 16 = 2). */
  CHECK_OK(datamunge_algorithms_tonelli_shanks_run(2, 7, NULL, true, &r));
  CHECK(r.result.exists && r.result.root == 3 && r.twos == 0 && r.step_count == 0);
  datamunge_algorithms_TonelliRun_free(&r);

  /* Non-residue, zero, p = 2 and reduction. */
  CHECK_OK(datamunge_algorithms_tonelli_shanks_run(3, 7, NULL, false, &r));
  CHECK(!r.result.exists && r.result.root == 0 && r.euler == 6);
  CHECK_OK(datamunge_algorithms_tonelli_shanks_run(26, 13, NULL, false, &r));
  CHECK(r.result.exists && r.reduced == 0 && r.products == 0);
  CHECK_OK(datamunge_algorithms_tonelli_shanks_run(5, 2, NULL, false, &r));
  CHECK(r.result.exists && r.result.root == 1);

  /* Every residue mod a highly two-adic prime: root^2 = n. */
  const uint64_t p = 65537;
  for (uint64_t n = 1; n < 2000; ++n) {
    CHECK_OK(datamunge_algorithms_tonelli_shanks_run(n, p, NULL, false, &r));
    if (r.result.exists) CHECK(r.result.root * r.result.root % p == n && r.result.root <= p / 2);
  }

  CHECK_STATUS(datamunge_algorithms_tonelli_shanks_run(3, 15, NULL, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Tonelli prime modulus required");
  datamunge_algorithms_TonelliOptions o = datamunge_algorithms_TonelliOptions_default();
  CHECK(o.max_products == 100000000 && o.max_nonresidue_tests == 1000000 && o.max_history_values == 1000000);
  o.max_products = 3;
  CHECK_STATUS(datamunge_algorithms_tonelli_shanks_run(10, 13, &o, false, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Tonelli products");
  o = datamunge_algorithms_TonelliOptions_default();
  o.max_nonresidue_tests = 1;
  CHECK_STATUS(datamunge_algorithms_tonelli_shanks_run(4, 17, &o, false, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Tonelli auxiliary search");
  o = datamunge_algorithms_TonelliOptions_default();
  o.max_history_values = 1;
  CHECK_STATUS(datamunge_algorithms_tonelli_shanks_run(10, 13, &o, true, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Tonelli history");
  CHECK(r.steps == NULL && r.candidates == NULL);
  datamunge_algorithms_TonelliRun_free(NULL);
  return check_finish();
}
