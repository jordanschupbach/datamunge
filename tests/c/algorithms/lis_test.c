/* C tests for datamunge/algorithms/lis.h. */
#include "../check.h"

#include <datamunge/algorithms/lis.h>
#include <stdint.h>

int main(void) {
  const int a[] = {10, 9, 2, 5, 3, 7, 101, 18};
  datamunge_algorithms_LISAnalysis an;
  CHECK_OK(datamunge_algorithms_lis_analyze(a, 8, &an));
  CHECK(an.length == 4);
  CHECK(an.sequence[0] == 2 && an.sequence[1] == 3 && an.sequence[2] == 7 && an.sequence[3] == 18);
  CHECK(an.indices[0] == 2 && an.indices[3] == 7);
  CHECK(an.work.appends == 4 && an.work.replacements == 4 && an.work.backtrack == 4);
  datamunge_algorithms_LISAnalysis_free(&an);
  CHECK(an.sequence == NULL);

  CHECK_OK(datamunge_algorithms_lis_analyze(NULL, 0, &an));
  CHECK(an.length == 0 && an.work.comparisons == 0);
  datamunge_algorithms_LISAnalysis_free(&an);

  /* Strict: equal values do not extend. */
  const int eq[] = {4, 4, 4};
  CHECK_OK(datamunge_algorithms_lis_analyze(eq, 3, &an));
  CHECK(an.length == 1 && an.work.replacements == 2);
  datamunge_algorithms_LISAnalysis_free(&an);

  datamunge_algorithms_LISTrace t;
  CHECK_OK(datamunge_algorithms_lis_trace(a, 8, 0, &t));
  CHECK(t.input_count == 8 && t.insertion_count == 8 && t.analysis.length == 4);
  CHECK(t.probe_count == t.analysis.work.comparisons);
  CHECK(t.predecessor[0] == SIZE_MAX && t.final_tail_count == 4);
  CHECK(t.insertions[0].before_count == 0 && t.insertions[0].after_count == 1);
  size_t expected = 2 * 8 + t.probe_count + t.final_tail_count;
  for (size_t i = 0; i < t.insertion_count; ++i)
    expected += 1 + t.insertions[i].before_count + t.insertions[i].after_count;
  CHECK(t.captured_entries == expected);
  const size_t exact = t.captured_entries;
  datamunge_algorithms_LISTrace_free(&t);
  CHECK_OK(datamunge_algorithms_lis_trace(a, 8, exact, &t));
  datamunge_algorithms_LISTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_lis_trace(a, 8, exact - 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "LIS actual capture quota");
  CHECK(t.insertions == NULL && t.probes == NULL);
  CHECK_STATUS(datamunge_algorithms_lis_trace(a, 8, 3, &t), DATAMUNGE_LENGTH_ERROR);
  return check_finish();
}
