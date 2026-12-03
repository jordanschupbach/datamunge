/** @file z_algorithm_test.c
 *  @brief The C Z-algorithm API: Z-arrays, traces, search, summaries and errors. */
#include <datamunge/algorithms/z_algorithm.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_ZArrayStats z;
  CHECK_OK(datamunge_algorithms_z_array_stats(datamunge_text_of("aabxaab"), &z));
  const size_t expect[] = {7, 1, 0, 0, 3, 1, 0};
  CHECK(z.size == 7);
  for (size_t i = 0; i < 7; ++i) CHECK(z.values[i] == expect[i]);
  CHECK(z.successful_comparisons <= z.comparisons);
  CHECK(z.comparisons <= 2 * 7);
  datamunge_algorithms_ZArrayStats_free(&z);
  CHECK(z.values == NULL);
  datamunge_algorithms_ZArrayStats_free(NULL);

  CHECK_OK(datamunge_algorithms_z_array_stats(datamunge_text_n(NULL, 0), &z));
  CHECK(z.size == 0 && z.comparisons == 0);
  datamunge_algorithms_ZArrayStats_free(&z);

  double trace[9 * 3];
  CHECK_OK(datamunge_algorithms_z_array_trace(datamunge_text_of("aaa"), trace));
  CHECK(trace[0] == 0 && trace[2] == 2);        /* positions */
  CHECK(trace[3] == 'a');                       /* symbol code */
  CHECK(trace[6] == 3 && trace[7] == 2 && trace[8] == 1); /* z */

  datamunge_algorithms_ZSearchStats s;
  CHECK_OK(datamunge_algorithms_z_search_stats(datamunge_text_of("aaaa"), datamunge_text_of("aa"), &s));
  CHECK(s.count == 3 && s.positions[0] == 0 && s.positions[2] == 2);
  CHECK(s.processed_symbols == 7);
  datamunge_algorithms_ZSearchStats_free(&s);
  CHECK_OK(datamunge_algorithms_z_search_stats(datamunge_text_of("ab"), datamunge_text_of(""), &s));
  CHECK(s.count == 3 && s.positions[2] == 2 && s.processed_symbols == 0);
  datamunge_algorithms_ZSearchStats_free(&s);
  CHECK_OK(datamunge_algorithms_z_search_stats(datamunge_text_of("ab"), datamunge_text_of("abc"), &s));
  CHECK(s.count == 0 && s.positions == NULL);

  const datamunge_text texts[] = {datamunge_text_of("abab"), datamunge_text_of("xx")};
  const datamunge_text pats[] = {datamunge_text_of("ab"), datamunge_text_of("")};
  double out[16];
  CHECK_OK(datamunge_algorithms_z_search_summary(texts, NULL, 2, pats, 2, out));
  CHECK(out[0] == 2 && out[1] == 2);   /* records */
  CHECK(out[2] == 6 && out[3] == 6);   /* text bytes */
  CHECK(out[4] == 2 && out[5] == 8);   /* matches: 2; empty pattern 5 + 3 */
  CHECK(out[6] == 1 && out[7] == 2);   /* matched records */
  CHECK(out[10] == 12 && out[11] == 0); /* processed symbols 7 + 5 */
  CHECK(out[12] == 20);                /* bound 2*6 + 2*4 */
  const uint8_t valid[] = {1, 0};
  CHECK_STATUS(datamunge_algorithms_z_search_summary(texts, valid, 2, pats, 2, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "NullableColumn::at cannot access null value");
  return check_finish();
}
