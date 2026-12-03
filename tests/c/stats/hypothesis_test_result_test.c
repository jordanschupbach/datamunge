/* C tests for datamunge/stats/hypothesis_test_result.h. */
#include <datamunge/stats/hypothesis_test_result.h>

#include "../check.h"

int main(void) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  CHECK(r.statistic == 0 && r.p_value == 0 && !r.has_conf_int && r.method == NULL);
  CHECK(r.alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED);
  CHECK_OK(datamunge_stats_HypothesisTestResult_set_method(&r, datamunge_text_of("One Sample t-test")));
  CHECK_STR(r.method, "One Sample t-test");
  CHECK_OK(datamunge_stats_HypothesisTestResult_set_method(&r, datamunge_text_of("Welch")));
  CHECK_STR(r.method, "Welch");
  r.alternative = DATAMUNGE_STATS_ALTERNATIVE_LESS;
  r.statistic = 2.5;
  datamunge_stats_HypothesisTestResult_clear(&r);
  CHECK(r.method == NULL && r.statistic == 0 && r.alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED);
  datamunge_stats_HypothesisTestResult_clear(NULL);
  return check_finish();
}
