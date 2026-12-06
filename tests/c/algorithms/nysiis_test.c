/** @file nysiis_test.c
 *  @brief Check arbitrary bytes, observed states and descriptive cohort counts. */
#include <datamunge/algorithms/nysiis.h>

#include "../check.h"

static datamunge_status observe(void* userdata, const datamunge_algorithms_NysiisStep* step) {
  size_t* steps = userdata;
  if (!*steps) {
    CHECK(step->stage.size == 6 && memcmp(step->stage.data, "prefix", 6) == 0);
    CHECK(step->before.size == 3 && memcmp(step->before.data, "MAC", 3) == 0);
    CHECK(step->after.size == 3 && memcmp(step->after.data, "MCC", 3) == 0);
  }
  ++*steps;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_algorithms_NysiisRun result = {0};
  size_t steps = 0;
  CHECK_OK(datamunge_algorithms_nysiis_trace(datamunge_text_of("mac"), 0, observe, &steps, &result));
  CHECK(steps == 8 && result.interior_tokens == 2 && result.suppressed_tokens == 1);
  CHECK_STR(result.key.data, "MC");
  CHECK_STR(result.uppercase.data, "MAC");
  CHECK_STR(result.rewritten.data, "MCC");
  const size_t cap = result.captured_entries;
  datamunge_algorithms_NysiisRun_free(&result);
  CHECK_OK(datamunge_algorithms_nysiis_trace(datamunge_text_of("mac"), cap, NULL, NULL, &result));
  CHECK(result.captured_entries == cap);
  datamunge_algorithms_NysiisRun_free(&result);
  CHECK_STATUS(datamunge_algorithms_nysiis_trace(datamunge_text_of("mac"), cap - 1, NULL, NULL, &result),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "NYSIIS: actual capture quota");

  const char raw[] = {'a', 0, 'b'};
  const char key[] = {'A', 0, 'B'};
  CHECK_OK(datamunge_algorithms_nysiis(datamunge_text_n(raw, sizeof raw), &result));
  CHECK(result.key.size == sizeof key && memcmp(result.key.data, key, sizeof key) == 0);
  datamunge_algorithms_NysiisRun_free(&result);

  const datamunge_text names[] = {{"Miller", 6}, {"Mueller", 7}, {NULL, 0}, {NULL, 0}};
  datamunge_algorithms_NysiisComparison comparison = {0};
  CHECK_OK(datamunge_algorithms_nysiis_compare_names(names, 4, 4, &comparison));
  CHECK(comparison.count == 4 && comparison.distinct_nysiis == 2 && comparison.equal_nysiis_pairs == 2);
  CHECK(comparison.distinct_soundex == 2 && comparison.equal_soundex_pairs == 2);
  CHECK(comparison.nysiis_keys[2].size == 0 && comparison.nysiis_keys[3].size == 0);
  datamunge_algorithms_NysiisComparison_free(&comparison);
  CHECK_STATUS(datamunge_algorithms_nysiis_compare_names(names, 4, 3, &comparison), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "NYSIIS cohort: row cap");
  return check_finish();
}
