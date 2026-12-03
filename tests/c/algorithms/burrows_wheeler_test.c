/** @file burrows_wheeler_test.c
 *  @brief The C BWT kernels: banana, binary bytes, merge-sort counters, budget, LF mapping and inversion. */
#include <datamunge/algorithms/burrows_wheeler.h>
#include <datamunge/base/alloc.h>
#include <string.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_BWTResult r;
  CHECK_OK(datamunge_algorithms_bwt_transform(datamunge_text_of("banana"), &r));
  CHECK(r.size == 6 && memcmp(r.transformed, "nnbaaa", 6) == 0 && r.index == 3);
  datamunge_algorithms_BWTResult_free(&r);
  CHECK(r.transformed == NULL);
  CHECK_OK(datamunge_algorithms_bwt_transform(datamunge_text_n("", 0), &r));
  CHECK(r.size == 0 && r.index == 0);
  datamunge_algorithms_BWTResult_free(&r);

  const datamunge_algorithms_BWTForwardOptions unlimited = {0};
  datamunge_algorithms_BWTForwardTrace t;
  CHECK_OK(datamunge_algorithms_bwt_transform_trace(datamunge_text_of("banana"), unlimited, &t));
  const size_t starts[6] = {5, 3, 1, 0, 4, 2};
  CHECK(memcmp(t.rotation_starts, starts, sizeof starts) == 0 && t.input_size == 6);
  /* Merge sort of 6 items: at most 11 comparisons, none equal. */
  CHECK(t.rotation_comparisons >= 6 && t.rotation_comparisons <= 11 && t.equal_rotation_comparisons == 0);
  CHECK(t.byte_comparisons >= t.rotation_comparisons);
  const size_t bytes = t.byte_comparisons;
  datamunge_algorithms_BWTForwardTrace_free(&t);
  datamunge_algorithms_BWTForwardOptions o = {bytes - 1};
  CHECK_STATUS(datamunge_algorithms_bwt_transform_trace(datamunge_text_of("banana"), o, &t), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "BWT byte-comparison budget exceeded");
  CHECK(t.input == NULL);
  o.max_byte_comparisons = bytes;
  CHECK_OK(datamunge_algorithms_bwt_transform_trace(datamunge_text_of("banana"), o, &t));
  datamunge_algorithms_BWTForwardTrace_free(&t);
  CHECK_OK(datamunge_algorithms_bwt_transform_trace(datamunge_text_of("aaaa"), unlimited, &t));
  CHECK(t.byte_comparisons == 4 * t.rotation_comparisons && t.equal_rotation_comparisons == t.rotation_comparisons);
  CHECK(t.rotation_comparisons == 4 && t.rotation_starts[0] == 0 && t.rotation_starts[3] == 3);
  datamunge_algorithms_BWTForwardTrace_free(&t);

  const char bin[4] = {(char)0xff, 0, (char)0x80, 0};
  CHECK_OK(datamunge_algorithms_bwt_transform(datamunge_text_n(bin, 4), &r));
  char* back = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_bwt_inverse(datamunge_text_n(r.transformed, r.size), r.index, &back, &n));
  CHECK(n == 4 && memcmp(back, bin, 4) == 0);
  datamunge_free(back);
  datamunge_algorithms_BWTResult_free(&r);

  datamunge_algorithms_BWTLFMapping m;
  CHECK_OK(datamunge_algorithms_bwt_lf_mapping(datamunge_text_of("nnbaaa"), &m));
  const size_t lf[6] = {4, 5, 3, 0, 1, 2}, rank[6] = {0, 1, 0, 0, 1, 2};
  CHECK(memcmp(m.lf, lf, sizeof lf) == 0 && memcmp(m.occurrence_rank, rank, sizeof rank) == 0);
  CHECK(strcmp(m.first_column, "aaabnn") == 0 && m.counts['a'] == 3 && m.starts['b'] == 3);
  datamunge_algorithms_BWTLFMapping_free(&m);

  datamunge_algorithms_BWTInverseTrace it;
  CHECK_OK(datamunge_algorithms_bwt_inverse_trace(datamunge_text_of("nnbaaa"), 3, &it));
  CHECK(strcmp(it.output, "banana") == 0 && it.step_count == 6 && it.steps[0].row == 3 && it.steps[0].output_index == 5);
  CHECK(it.steps[0].value == 'a' && it.input.index == 3);
  datamunge_algorithms_BWTInverseTrace_free(&it);
  CHECK_STATUS(datamunge_algorithms_bwt_inverse(datamunge_text_of("abc"), 3, &back, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BWT primary index is outside the last column");
  CHECK_STATUS(datamunge_algorithms_bwt_inverse_trace(datamunge_text_n("", 0), 1, &it), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(it.output == NULL);
  return check_finish();
}
