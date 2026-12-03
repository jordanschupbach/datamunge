/* C tests for datamunge/algorithms/toom3.h */
#include <datamunge/algorithms/toom3.h>
#include <string.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_ToomRun r;
  char nines[201];
  size_t i;
  CHECK_OK(datamunge_algorithms_toom3_run("12", 2, "34", 2, NULL, &r));
  CHECK_STR(r.value, "408");
  CHECK(r.schoolbook_calls == 1 && r.scalar_products == 4 && r.steps == NULL);
  datamunge_algorithms_ToomRun_free(&r);
  CHECK_OK(datamunge_algorithms_toom3_run("", 0, "123", 3, NULL, &r));
  CHECK_STR(r.value, "0");
  datamunge_algorithms_ToomRun_free(&r);
  CHECK_OK(datamunge_algorithms_toom3_run("00012", 5, "003", 3, NULL, &r));
  CHECK_STR(r.value, "36");
  datamunge_algorithms_ToomRun_free(&r);

  /* (10^100 - 1)^2 = 99..9800..01 exercises Toom-3 and Karatsuba. */
  memset(nines, '9', 100);
  nines[100] = '\0';
  CHECK_OK(datamunge_algorithms_toom3_run(nines, 100, nines, 100, NULL, &r));
  {
    int ok = strlen(r.value) == 200 && r.value[99] == '8' && r.value[199] == '1';
    for (i = 0; i < 99; ++i) ok &= r.value[i] == '9';
    for (i = 100; i < 199; ++i) ok &= r.value[i] == '0';
    CHECK(ok);
  }
  CHECK(r.toom_calls > 0 && r.karatsuba_calls > 0 && r.schoolbook_calls > 0);
  datamunge_algorithms_ToomRun_free(&r);

  datamunge_algorithms_ToomOptions o = datamunge_algorithms_ToomOptions_default();
  o.toom_leaf = 2;
  o.karatsuba_leaf = 1;
  CHECK_OK(datamunge_algorithms_toom3_trace("123456", 6, "789012", 6, &o, &r));
  CHECK_STR(r.value, "97408265472");
  CHECK(r.step_count > 0 && strcmp(r.steps[r.step_count - 1].kind, "toom3") == 0);
  CHECK(r.steps[r.step_count - 1].product_count == 5 && r.steps[r.step_count - 1].interpolated_count == 5);
  CHECK(r.steps[r.step_count - 1].depth == 0 && r.steps[r.step_count - 1].split == 2);
  CHECK_STR(r.steps[r.step_count - 1].left.values[0], "6");
  datamunge_algorithms_ToomRun_free(&r);
  datamunge_algorithms_ToomRun_free(NULL);

  CHECK_STATUS(datamunge_algorithms_toom3_run("-1", 2, "2", 1, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Toom decimal bytes");
  o = datamunge_algorithms_ToomOptions_default();
  o.max_digits = 2;
  CHECK_STATUS(datamunge_algorithms_toom3_run("123", 3, "456", 3, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Toom complete digits");
  o = datamunge_algorithms_ToomOptions_default();
  o.toom_leaf = 0;
  CHECK_STATUS(datamunge_algorithms_toom3_run("1", 1, "2", 1, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Toom positive crossovers");
  o = datamunge_algorithms_ToomOptions_default();
  o.max_operations = 3;
  CHECK_STATUS(datamunge_algorithms_toom3_run("12", 2, "34", 2, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Toom arithmetic work");
  o = datamunge_algorithms_ToomOptions_default();
  o.max_records = 1;
  o.toom_leaf = 2;
  o.karatsuba_leaf = 1;
  CHECK_STATUS(datamunge_algorithms_toom3_trace("123456", 6, "789012", 6, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Toom records");
  return check_finish();
}
