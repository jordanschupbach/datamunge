/** @file ruzzo_tompa_test.c
 *  @brief The C Ruzzo-Tompa producer: the paper's example, traces, fixtures and errors. */
#include <datamunge/algorithms/ruzzo_tompa.h>
#include <float.h>
#include <math.h>

#include "../check.h"

int main(void) {
  /* Ruzzo & Tompa's example: 4,-5,3,-3,1,2,-2,2,-2,1,5 -> [0,1)=4, [2,3)=3, [4,11)=7. */
  const double s[11] = {4, -5, 3, -3, 1, 2, -2, 2, -2, 1, 5};
  datamunge_algorithms_RuzzoRun r;
  CHECK_OK(datamunge_algorithms_ruzzo_tompa_run(s, 11, datamunge_algorithms_RuzzoOptions_default(), 1, &r));
  CHECK(r.segments_size == 3);
  CHECK(r.segments[0].begin == 0 && r.segments[0].end == 1 && r.segments[0].score == 4);
  CHECK(r.segments[1].begin == 2 && r.segments[1].end == 3 && r.segments[1].score == 3);
  CHECK(r.segments[2].begin == 4 && r.segments[2].end == 11 && r.segments[2].score == 7);
  CHECK(r.values == 11 && r.positive_seeds == 7 && r.steps_size == 11);
  CHECK(r.steps[0].seeded && !r.steps[1].seeded && r.steps[10].prefix_after == 6.0L);
  CHECK(r.steps[10].candidates_size == 3);
  CHECK(r.step_candidates[r.steps[10].candidates_offset + 2].score == 7);
  size_t comps = 0, absorbed = 0;
  for (size_t i = 0; i < r.steps_size; ++i) {
    comps += r.steps[i].comparisons;
    absorbed += r.steps[i].absorbed;
  }
  CHECK(comps == r.comparisons && absorbed == r.absorbed);
  datamunge_algorithms_RuzzoRun_free(&r);
  datamunge_algorithms_RuzzoRun_free(NULL);

  double alt[15];
  CHECK_OK(datamunge_algorithms_ruzzo_alternating_scores(8, alt));
  CHECK(alt[0] == 1 && alt[1] == -1 && alt[14] == 1);
  CHECK_OK(datamunge_algorithms_ruzzo_tompa_run(alt, 15, datamunge_algorithms_RuzzoOptions_default(), 0, &r));
  CHECK(r.segments_size == 8 && r.steps == NULL);
  datamunge_algorithms_RuzzoRun_free(&r);
  CHECK_OK(datamunge_algorithms_ruzzo_tompa_run(NULL, 0, datamunge_algorithms_RuzzoOptions_default(), 1, &r));
  CHECK(r.segments_size == 0 && r.values == 0);
  datamunge_algorithms_RuzzoRun_free(&r);

  CHECK_STATUS(datamunge_algorithms_ruzzo_alternating_scores(500001, NULL), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Ruzzo: fixture policy");
  const double bad[2] = {1, NAN};
  CHECK_STATUS(datamunge_algorithms_ruzzo_tompa_run(bad, 2, datamunge_algorithms_RuzzoOptions_default(), 0, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Ruzzo: nonfinite source");
  const double huge[2] = {DBL_MAX, DBL_MAX};
  CHECK_STATUS(datamunge_algorithms_ruzzo_tompa_run(huge, 2, datamunge_algorithms_RuzzoOptions_default(), 0, &r),
               DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Ruzzo: represented segment score");
  datamunge_algorithms_RuzzoOptions o = {10, 0, 0};
  CHECK_STATUS(datamunge_algorithms_ruzzo_tompa_run(s, 11, o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Ruzzo: source policy");
  o.max_values = 0;
  o.max_comparisons = 2;
  CHECK_STATUS(datamunge_algorithms_ruzzo_tompa_run(s, 11, o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Ruzzo: comparison policy");
  o.max_comparisons = 0;
  o.max_trace_entries = 3;
  CHECK_STATUS(datamunge_algorithms_ruzzo_tompa_run(s, 11, o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Ruzzo: history policy");
  return check_finish();
}
