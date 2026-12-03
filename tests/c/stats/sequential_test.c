/* C tests for datamunge/stats/sequential.h. */
#include <datamunge/stats/sequential.h>

#include "../check.h"

int main(void) {
  datamunge_stats_SequentialProbabilityRatioTest t;
  CHECK_OK(datamunge_stats_SequentialProbabilityRatioTest_init(&t, .05, .2));
  CHECK_NEAR(t.lower_boundary, log(.2 / .95), 1e-15);
  CHECK_NEAR(t.upper_boundary, log(.8 / .05), 1e-15);
  datamunge_stats_SequentialDecision d;
  CHECK_OK(datamunge_stats_SequentialProbabilityRatioTest_observe(&t, 1.0, &d));
  CHECK(d == DATAMUNGE_STATS_SEQUENTIAL_CONTINUE);
  CHECK_OK(datamunge_stats_SequentialProbabilityRatioTest_observe(&t, 3.0, &d));
  CHECK(d == DATAMUNGE_STATS_SEQUENTIAL_ACCEPT_ALTERNATIVE);
  CHECK_OK(datamunge_stats_SequentialProbabilityRatioTest_observe(&t, -100.0, &d)); /* absorbing */
  CHECK(d == DATAMUNGE_STATS_SEQUENTIAL_ACCEPT_ALTERNATIVE && t.log_likelihood_ratio == 4.0L);
  CHECK_STATUS(datamunge_stats_SequentialProbabilityRatioTest_observe(&t, NAN, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "sequential test: log likelihood increment cannot be NaN");
  CHECK_OK(datamunge_stats_SequentialProbabilityRatioTest_init(&t, .05, .2));
  CHECK_OK(datamunge_stats_SequentialProbabilityRatioTest_observe(&t, -2.0, &d));
  CHECK(d == DATAMUNGE_STATS_SEQUENTIAL_ACCEPT_NULL);
  CHECK_STATUS(datamunge_stats_SequentialProbabilityRatioTest_init(&t, 0.0, .2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "sequential test: alpha and beta must be positive and sum to less than one");
  CHECK_STATUS(datamunge_stats_SequentialProbabilityRatioTest_init(&t, .6, .5), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "sequential test: alpha and beta must sum to less than one");

  datamunge_stats_BoundedMeanConfidenceSequence s;
  CHECK_OK(datamunge_stats_BoundedMeanConfidenceSequence_init(&s, 2, 3, .95, 1));
  datamunge_stats_BoundedMeanInterval i = datamunge_stats_BoundedMeanConfidenceSequence_current(&s);
  CHECK(i.size == 0 && !i.has_estimate && i.lower == 2 && i.upper == 3);
  CHECK_OK(datamunge_stats_BoundedMeanConfidenceSequence_observe(&s, 2.5, &i));
  CHECK(i.size == 1 && i.has_estimate && i.estimate == 2.5);
  CHECK(i.lower >= 2 && i.upper <= 3 && i.lower <= 2.5 && i.upper >= 2.5);
  double width = i.upper - i.lower;
  for (int k = 0; k < 1000; ++k) CHECK_OK(datamunge_stats_BoundedMeanConfidenceSequence_observe(&s, 2.5, &i));
  CHECK(i.upper - i.lower < width && i.upper - i.lower < 0.2);
  CHECK_NEAR(i.estimate, 2.5, 1e-12);
  CHECK_STATUS(datamunge_stats_BoundedMeanConfidenceSequence_observe(&s, 3.5, &i), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bounded mean confidence sequence: observation outside bounds");
  s.size = (size_t)-1;
  CHECK_STATUS(datamunge_stats_BoundedMeanConfidenceSequence_observe(&s, 2.5, &i), DATAMUNGE_OVERFLOW);
  CHECK_STATUS(datamunge_stats_BoundedMeanConfidenceSequence_init(&s, 3, 2, .95, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bounded mean confidence sequence: invalid bounds, confidence or precision");
  return check_finish();
}
