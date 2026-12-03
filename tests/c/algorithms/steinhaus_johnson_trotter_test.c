/* C tests for datamunge/algorithms/steinhaus_johnson_trotter.h */
#include <datamunge/algorithms/steinhaus_johnson_trotter.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_SJTRun r;
  CHECK_OK(datamunge_algorithms_sjt_run(3, NULL, &r));
  CHECK(r.permutation_count == 6 && r.adjacent_swaps == 5);
  {
    /* 123 132 312 321 231 213 */
    const int expected[18] = {1, 2, 3, 1, 3, 2, 3, 1, 2, 3, 2, 1, 2, 3, 1, 2, 1, 3};
    CHECK(memcmp(r.permutations, expected, sizeof expected) == 0);
    size_t k, ok = 1;
    for (k = 1; k < 6; ++k) { /* adjacent rows differ by one adjacent swap */
      int diff = 0, i;
      for (i = 0; i < 3; ++i) diff += r.permutations[k * 3 + i] != r.permutations[(k - 1) * 3 + i];
      ok &= diff == 2;
    }
    CHECK(ok);
  }
  CHECK(r.value_positions[0] == 0 && r.value_positions[5 * 3 + 2] == 2); /* last row 213: value 3 at position 2 */
  CHECK(r.history == NULL && r.history_count == 0);
  datamunge_algorithms_SJTRun_free(&r);

  CHECK_OK(datamunge_algorithms_sjt_trace(3, NULL, &r));
  CHECK(r.history_count == 6 && r.history[0].from == -1 && r.history[1].mobile == 3);
  CHECK(r.history[0].directions[1] == -1);
  datamunge_algorithms_SJTRun_free(&r);
  datamunge_algorithms_SJTRun_free(NULL);

  CHECK_OK(datamunge_algorithms_sjt_run(0, NULL, &r));
  CHECK(r.permutation_count == 1 && r.mobile_tests == 0);
  datamunge_algorithms_SJTRun_free(&r);

  datamunge_algorithms_SJTOptions o = datamunge_algorithms_SJTOptions_default();
  CHECK(o.max_permutations == 1000000 && o.max_history_values == 5000000);
  o.max_permutations = 5;
  CHECK_STATUS(datamunge_algorithms_sjt_run(3, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SJT: factorial rows");
  o = datamunge_algorithms_SJTOptions_default();
  o.max_mobile_tests = 10;
  CHECK_STATUS(datamunge_algorithms_sjt_run(3, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SJT: mobile tests");
  CHECK_STATUS(datamunge_algorithms_sjt_run(30, NULL, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_algorithms_sjt_run(2147483647u, NULL, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SJT: int indices");
  return check_finish();
}
