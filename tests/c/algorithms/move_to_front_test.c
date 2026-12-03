/** @file move_to_front_test.c
 *  @brief C tests for the move-to-front transform. */
#include <datamunge/algorithms/move_to_front.h>

#include "../check.h"

int main(void) {
  const char* text = "bananaaa";
  int ranks[8];
  datamunge_algorithms_MTFWork w;
  datamunge_algorithms_MTFStep steps[8];
  CHECK_OK(datamunge_algorithms_mtf_encode(text, 8, ranks, &w, steps));
  CHECK(ranks[0] == 'b' && ranks[1] == 'b' && ranks[2] == 'n' && ranks[3] == 1 && ranks[4] == 1 && ranks[5] == 1);
  CHECK(ranks[6] == 0 && ranks[7] == 0);
  CHECK(steps[0].comparisons == 'b' + 1u && steps[0].front_before == 0 && steps[1].front_before == 'b');
  size_t shifts = 0;
  for (int i = 0; i < 8; ++i) shifts += (size_t)ranks[i];
  CHECK(w.shifts == shifts);
  char back[9] = {0};
  CHECK_OK(datamunge_algorithms_mtf_decode(ranks, 8, back, &w, NULL));
  CHECK_STR(back, text);
  CHECK(w.comparisons == 0);
  const int bad[2] = {0, 256};
  CHECK_STATUS(datamunge_algorithms_mtf_decode(bad, 2, back, NULL, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MTF: rank must lie in0..255");
  size_t q;
  CHECK_OK(datamunge_algorithms_mtf_trace_quota(5, 15, &q));
  CHECK(q == 15);
  CHECK_STATUS(datamunge_algorithms_mtf_trace_quota(5, 14, &q), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "MTF: capture quota exceeded");
  datamunge_algorithms_MTFIndexSummary s;
  const int r4[4] = {0, 0, 2, 7};
  CHECK_OK(datamunge_algorithms_mtf_index_summary(r4, 4, &s));
  CHECK(s.count == 4 && s.zeros == 2 && s.one_to_three == 1 && s.four_or_more == 1);
  CHECK(s.mean == 2.25 && s.median == 1.0 && s.entropy_bits == 1.5);
  CHECK_OK(datamunge_algorithms_mtf_index_summary(NULL, 0, &s));
  CHECK(s.count == 0 && s.mean == 0);
  CHECK(strlen(datamunge_algorithms_mtf_demo_text()) == 79);
  return check_finish();
}
