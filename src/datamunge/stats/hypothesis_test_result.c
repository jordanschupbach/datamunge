/** @file hypothesis_test_result.c
 *  @brief Lifetime helpers of the C hypothesis-test result record. */
#include <datamunge/stats/hypothesis_test_result.h>
#include <datamunge/base/alloc.h>

#include <string.h>

datamunge_stats_HypothesisTestResult datamunge_stats_HypothesisTestResult_init(void) {
  datamunge_stats_HypothesisTestResult r;
  memset(&r, 0, sizeof r);
  r.alternative = DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED;
  r.method = NULL;
  return r;
}

datamunge_status datamunge_stats_HypothesisTestResult_set_method(datamunge_stats_HypothesisTestResult* result,
                                                                 datamunge_text method) {
  char* copy = NULL;
  DATAMUNGE_TRY(datamunge_text_dup(method, &copy));
  datamunge_free(result->method);
  result->method = copy;
  return DATAMUNGE_OK;
}

void datamunge_stats_HypothesisTestResult_clear(datamunge_stats_HypothesisTestResult* result) {
  if (!result) return;
  datamunge_free(result->method);
  *result = datamunge_stats_HypothesisTestResult_init();
}
