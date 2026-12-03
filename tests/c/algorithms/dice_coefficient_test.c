/** @file dice_coefficient_test.c
 *  @brief The C Dice kernels: overlap normalization, coefficient, consumption trace and errors. */
#include <datamunge/algorithms/dice_coefficient.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_DiceOverlap o;
  CHECK_OK(datamunge_algorithms_dice_overlap_counts(3, 5, 2, true, &o));
  CHECK(o.total == 8 && o.union_count == 6 && o.coefficient == 0.5 && o.jaccard == 2.0 / 6.0);
  CHECK_OK(datamunge_algorithms_dice_overlap_counts(0, 0, 0, false, &o));
  CHECK(o.coefficient == 0.0 && o.jaccard == 0.0);
  CHECK_STATUS(datamunge_algorithms_dice_overlap_counts(1, 5, 2, true, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dice_overlap_counts: intersection exceeds a side");
  CHECK_STATUS(datamunge_algorithms_dice_overlap_counts(SIZE_MAX, 1, 0, true, &o), DATAMUNGE_LENGTH_ERROR);

  double d = 0;
  CHECK_OK(datamunge_algorithms_dice_coefficient(datamunge_text_of("night"), datamunge_text_of("nacht"), &d));
  CHECK(d == 0.25);
  CHECK_OK(datamunge_algorithms_dice_coefficient(datamunge_text_of("a"), datamunge_text_of("a"), &d));
  CHECK(d == 1.0);
  CHECK_OK(datamunge_algorithms_dice_coefficient(datamunge_text_of("a"), datamunge_text_of("ab"), &d));
  CHECK(d == 0.0);

  datamunge_algorithms_DiceTrace t;
  CHECK_OK(datamunge_algorithms_dice_coefficient_trace(datamunge_text_of("aaa"), datamunge_text_of("aab"), 0, &t));
  CHECK(t.overlap.left_bigrams == 2 && t.overlap.shared == 1 && t.overlap.coefficient == 0.5);
  CHECK(t.count_size == 2 && t.counts[0].key == 0x6161 && t.counts[0].left_count == 2 && t.counts[0].shared_count == 1);
  CHECK(t.counts[1].key == 0x6162 && t.counts[1].left_count == 0 && t.counts[1].right_count == 1);
  CHECK(t.event_count == 2 && t.events[0].matched && t.events[0].remaining_before == 2 && !t.events[1].matched);
  CHECK(t.work.left_updates == 2 && t.work.matches == 1 && t.work.misses == 1);
  CHECK(t.left.size == 3 && t.right.data[2] == 'b');
  datamunge_algorithms_DiceTrace_free(&t);
  CHECK(t.events == NULL);
  CHECK_STATUS(datamunge_algorithms_dice_coefficient_trace(datamunge_text_of("aaa"), datamunge_text_of("aab"), 3, &t),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "dice_coefficient_trace: complete occurrence cap or event capacity");
  CHECK_OK(datamunge_algorithms_dice_coefficient_trace(datamunge_text_n(NULL, 0), datamunge_text_n(NULL, 0), 0, &t));
  CHECK(t.overlap.coefficient == 1.0 && t.count_size == 0);
  datamunge_algorithms_DiceTrace_free(&t);
  return check_finish();
}
