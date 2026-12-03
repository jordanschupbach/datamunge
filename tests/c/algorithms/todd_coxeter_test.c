/* C tests for datamunge/algorithms/todd_coxeter.h */
#include <datamunge/algorithms/todd_coxeter.h>
#include <string.h>

#include "../check.h"

int main(void) {
  /* S3 = <a, b | a^3, b^2, abab> */
  const int a3[3] = {1, 1, 1}, b2[2] = {2, 2}, abab[4] = {1, 2, 1, 2}, h[1] = {2};
  const int* rw[3] = {a3, b2, abab};
  const size_t rs[3] = {3, 2, 4};
  const int* hw[1] = {h};
  const size_t hs[1] = {1};
  datamunge_algorithms_ToddWords rel = {rw, rs, 3}, none = {NULL, NULL, 0}, sub = {hw, hs, 1};
  datamunge_algorithms_ToddRun r;
  long long index = 0;
  CHECK_OK(datamunge_algorithms_todd_coxeter_run(2, rel, none, NULL, &r));
  CHECK(r.closed && r.index == 6 && strcmp(r.stop, "complete") == 0 && r.columns == 4 && r.live_count == 6);
  CHECK(r.compact_table != NULL && r.live[0] == 0 && r.steps == NULL);
  datamunge_algorithms_ToddRun_free(&r);

  CHECK_OK(datamunge_algorithms_todd_coxeter_trace(2, rel, sub, NULL, &r));
  CHECK(r.closed && r.index == 3 && r.step_count > 0 && strcmp(r.steps[0].action, "define") == 0);
  CHECK(r.definitions >= 3 && r.word_scans > 0);
  {
    size_t k, scans = 0;
    for (k = 0; k < r.step_count; ++k)
      if (strcmp(r.steps[k].action, "subgroup") == 0) scans += r.steps[k].word_size == 1 && r.steps[k].word[0] == 2;
    CHECK(scans > 0); /* b is internal symbol 2 */
  }
  datamunge_algorithms_ToddRun_free(&r);
  datamunge_algorithms_ToddRun_free(NULL);

  /* Free group on one generator: infinite index, stopped by the coset cap. */
  datamunge_algorithms_ToddOptions o = datamunge_algorithms_ToddOptions_default();
  o.max_cosets = 10;
  CHECK_OK(datamunge_algorithms_todd_coxeter_run(1, none, none, &o, &r));
  CHECK(!r.closed && r.index == -1 && strcmp(r.stop, "coset limit") == 0 && r.rows == 10 && r.compact_table == NULL);
  datamunge_algorithms_ToddRun_free(&r);
  o = datamunge_algorithms_ToddOptions_default();
  o.max_operations = 5;
  CHECK_OK(datamunge_algorithms_todd_coxeter_run(2, rel, none, &o, &r));
  CHECK(strcmp(r.stop, "operation limit") == 0 && r.operations == 5);
  datamunge_algorithms_ToddRun_free(&r);

  CHECK_OK(datamunge_algorithms_todd_coxeter_index(2, rel, none, 100, &index));
  CHECK(index == 6);
  CHECK_OK(datamunge_algorithms_todd_coxeter_index(1, none, none, 5, &index));
  CHECK(index == -1);
  CHECK_STATUS(datamunge_algorithms_todd_coxeter_index(2, rel, none, 0, &index), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Todd positive coset cap");

  const int bad[1] = {3};
  const int* bw[1] = {bad};
  const size_t bs[1] = {1};
  datamunge_algorithms_ToddWords badw = {bw, bs, 1};
  CHECK_STATUS(datamunge_algorithms_todd_coxeter_run(2, badw, none, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Todd signed generator");
  CHECK_STATUS(datamunge_algorithms_todd_coxeter_run(-1, rel, none, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Todd generator/coset controls");
  o = datamunge_algorithms_ToddOptions_default();
  o.max_word_symbols = 5;
  CHECK_STATUS(datamunge_algorithms_todd_coxeter_run(2, rel, none, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Todd complete words");
  o = datamunge_algorithms_ToddOptions_default();
  o.max_history_values = 3;
  CHECK_STATUS(datamunge_algorithms_todd_coxeter_trace(2, rel, none, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Todd history");
  return check_finish();
}
