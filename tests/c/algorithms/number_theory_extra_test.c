/** @file number_theory_extra_test.c
 *  @brief The C bounded Fermat factorization API: splits, shortcuts, budgets and traces. */
#include "../../../src/datamunge/base/platform/wide_integer.h"
#include <datamunge/algorithms/number_theory_extra.h>
#include <string.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_FermatOutcome o;
  CHECK_OK(datamunge_algorithms_fermat_factor_work(5959, 5000000, &o));
  CHECK(o.returned_factor == 59 && o.cofactor == 101 && o.trials == 3 && o.increments == 2);
  CHECK(o.start_a == 78 && o.last_a == 80 && o.last_b == 21 && o.proper_split);
  CHECK(o.stop == DATAMUNGE_ALGORITHMS_FERMAT_STOP_FACTOR);

  CHECK_OK(datamunge_algorithms_fermat_factor_work(10, 1, &o));
  CHECK(o.returned_factor == 2 && o.cofactor == 5 && o.trials == 0 && o.stop == DATAMUNGE_ALGORITHMS_FERMAT_STOP_EVEN);
  CHECK_OK(datamunge_algorithms_fermat_factor_work(2, 1, &o));
  CHECK(!o.proper_split && o.cofactor == 1);

  /* A prime reaches its trivial pair at a = (n + 1) / 2. */
  CHECK_OK(datamunge_algorithms_fermat_factor_work(7, 100, &o));
  CHECK(o.returned_factor == 7 && o.cofactor == 1 && o.last_a == 4 && o.stop == DATAMUNGE_ALGORITHMS_FERMAT_STOP_TRIVIAL_PAIR);

  /* A perfect square splits on the first trial. */
  CHECK_OK(datamunge_algorithms_fermat_factor_work(9, 1, &o));
  CHECK(o.returned_factor == 3 && o.cofactor == 3 && o.trials == 1 && o.last_b == 0);

  /* Budget exhaustion makes no claim. */
  CHECK_OK(datamunge_algorithms_fermat_factor_work(5959, 2, &o));
  CHECK(o.stop == DATAMUNGE_ALGORITHMS_FERMAT_STOP_TRIAL_LIMIT && o.returned_factor == 5959 && o.cofactor == 0);

  CHECK_STATUS(datamunge_algorithms_fermat_factor_work(1, 5, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Fermat requires n>=2 and a positive trial budget");
  CHECK_STATUS(datamunge_algorithms_fermat_factor_work(15, 0, &o), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_algorithms_FermatTrace t;
  CHECK_OK(datamunge_algorithms_fermat_factor_trace(5959, 5000000, 1000000, &t));
  CHECK(t.row_count == 3 && t.captured_entries == 3 && t.outcome.returned_factor == 59);
  CHECK(t.rows[0].a == 78 && dm_u128_cmp(t.rows[0].difference, dm_u128_word(125)) == 0 && t.rows[0].b == 11 && !t.rows[0].square);
  CHECK(t.rows[2].square && dm_u128_cmp(t.rows[2].difference, dm_u128_word(441)) == 0);
  datamunge_algorithms_FermatTrace_free(&t);
  CHECK(t.rows == NULL && t.row_count == 0);

  /* Large inputs with many trials grow the history. */
  CHECK_OK(datamunge_algorithms_fermat_factor_trace(1000003ULL * 1000033ULL + 0, 5000000, 0, &t));
  CHECK(t.row_count == t.outcome.trials);
  datamunge_algorithms_FermatTrace_free(&t);
  CHECK_OK(datamunge_algorithms_fermat_factor_trace(101, 5000000, 0, &t));
  CHECK(t.row_count == 41 && t.outcome.stop == DATAMUNGE_ALGORITHMS_FERMAT_STOP_TRIVIAL_PAIR);
  datamunge_algorithms_FermatTrace_free(&t);

  CHECK_STATUS(datamunge_algorithms_fermat_factor_trace(101, 5000000, 5, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Fermat capture record limit exceeded");
  CHECK(t.rows == NULL);
  datamunge_algorithms_FermatTrace_free(NULL);

  CHECK_STR(datamunge_algorithms_fermat_stop_name(DATAMUNGE_ALGORITHMS_FERMAT_STOP_EVEN), "even");
  CHECK_STR(datamunge_algorithms_fermat_stop_name(DATAMUNGE_ALGORITHMS_FERMAT_STOP_TRIVIAL_PAIR), "trivial pair");
  CHECK_STR(datamunge_algorithms_fermat_stop_name(DATAMUNGE_ALGORITHMS_FERMAT_STOP_TRIAL_LIMIT), "trial limit");
  CHECK_STR(datamunge_algorithms_fermat_stop_name((datamunge_algorithms_FermatStop)9), "unknown");
  return check_finish();
}
