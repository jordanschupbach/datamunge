/* C tests for algorithms/interpolation_search.h. */
#include <datamunge/algorithms/interpolation_search.h>
#include <limits.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_InterpolationSearchOptions none = {0, 0};
  const int a[] = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
  datamunge_algorithms_InterpolationSearchRun r;
  CHECK_OK(datamunge_algorithms_interpolation_search_run(a, 10, 70, none, &r));
  CHECK(r.result.found && r.result.index == 6 && r.result.probes == 1);
  CHECK(r.work.endpoint_guards == 2 && r.work.flat_tests == 1 && r.work.key_comparisons == 1);
  CHECK_OK(datamunge_algorithms_interpolation_search_run(a, 10, 5, none, &r));
  CHECK(!r.result.found && r.result.index == -1 && r.result.probes == 0 && r.work.endpoint_guards == 1);
  CHECK_OK(datamunge_algorithms_interpolation_search_run(a, 10, 101, none, &r));
  CHECK(!r.result.found && r.work.endpoint_guards == 2);
  CHECK_OK(datamunge_algorithms_interpolation_search_run(NULL, 0, 1, none, &r));
  CHECK(!r.result.found && r.result.probes == 0);

  const int flat[] = {4, 4, 4};
  CHECK_OK(datamunge_algorithms_interpolation_search_run(flat, 3, 4, none, &r));
  CHECK(r.result.found && r.result.index == 0 && r.work.key_comparisons == 0);

  const int ext[] = {INT_MIN, 0, INT_MAX};
  datamunge_algorithms_InterpolationSearchTrace t;
  CHECK_OK(datamunge_algorithms_interpolation_search_trace(ext, 3, 0, none, &t));
  CHECK(t.run.result.found && t.run.result.index == 1);
  CHECK(t.probe_count == 1 && t.probes[0].numerator == 2147483648u && t.probes[0].denominator == 4294967295u);
  CHECK(t.probes[0].offset == 1 && t.probes[0].position == 1); /* floor(2^32 / (2^32 - 1)) */
  datamunge_algorithms_InterpolationSearchTrace_free(&t);

  const datamunge_algorithms_InterpolationSearchOptions small = {5, 0};
  CHECK_STATUS(datamunge_algorithms_interpolation_search_run(a, 10, 70, small, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "interpolation complete input size");
  const int b[] = {1, 2, 4, 8, 16, 32, 64, 128};
  const datamunge_algorithms_InterpolationSearchOptions one = {0, 1};
  CHECK_STATUS(datamunge_algorithms_interpolation_search_trace(b, 8, 32, one, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "interpolation actual probe cap");
  CHECK_OK(datamunge_algorithms_interpolation_search_trace(b, 8, 32, none, &t));
  CHECK(t.run.result.found && t.run.result.index == 5 && t.probe_count == t.run.result.probes);
  datamunge_algorithms_InterpolationSearchTrace_free(&t);
  datamunge_algorithms_InterpolationSearchTrace_free(NULL);
  return check_finish();
}
