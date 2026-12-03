/* C tests for datamunge/algorithms/boyer_moore.h. */
#include "../check.h"

#include <datamunge/algorithms/boyer_moore.h>
#include <datamunge/base/alloc.h>

int main(void) {
  size_t* m = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_algorithms_boyer_moore_search(datamunge_text_of("abababa"), datamunge_text_of("aba"), &m, &count));
  CHECK(count == 3 && m[0] == 0 && m[1] == 2 && m[2] == 4);
  datamunge_free(m);
  CHECK_OK(datamunge_algorithms_boyer_moore_search(datamunge_text_of("abc"), datamunge_text_of(""), &m, &count));
  CHECK(count == 0 && m == NULL);
  CHECK_OK(datamunge_algorithms_boyer_moore_search(datamunge_text_of("ab"), datamunge_text_of("abc"), &m, &count));
  CHECK(count == 0);
  CHECK_OK(datamunge_algorithms_boyer_moore_search(datamunge_text_n("x\0y\0y", 5), datamunge_text_n("\0y", 2), &m, &count));
  CHECK(count == 2 && m[0] == 1 && m[1] == 3);
  datamunge_free(m);

  datamunge_algorithms_BoyerMooreTables t;
  CHECK_OK(datamunge_algorithms_boyer_moore_tables(datamunge_text_of("abab"), &t));
  CHECK(t.last['a'] == 2 && t.last['b'] == 3 && t.last['z'] == -1);
  CHECK(t.good_suffix_count == 5);
  CHECK(t.good_suffix[0] == 2); /* full-match shift = period of "abab" */
  for (size_t i = 0; i < t.good_suffix_count; ++i) CHECK(t.good_suffix[i] > 0);
  datamunge_algorithms_BoyerMooreTables_free(&t);
  CHECK(t.good_suffix == NULL);
  CHECK_OK(datamunge_algorithms_boyer_moore_tables(datamunge_text_of(""), &t));
  CHECK(t.good_suffix_count == 1 && t.last[0] == -1);
  datamunge_algorithms_BoyerMooreTables_free(&t);

  datamunge_algorithms_BoyerMooreTrace tr;
  CHECK_OK(datamunge_algorithms_boyer_moore_trace(datamunge_text_of("aaaa"), datamunge_text_of("aa"), &tr));
  CHECK(tr.match_count == 3 && tr.alignment_count == 3);
  CHECK(tr.text_size == 4 && tr.pattern_size == 2 && tr.comparisons == 6);
  CHECK(tr.alignments[0].matched && tr.alignments[0].shift == 1 && tr.alignments[0].mismatch_index == 2);
  size_t sum = 0;
  for (size_t i = 0; i < tr.alignment_count; ++i) sum += tr.alignments[i].comparisons;
  CHECK(sum == tr.comparisons);
  datamunge_algorithms_BoyerMooreTrace_free(&tr);
  CHECK_OK(datamunge_algorithms_boyer_moore_trace(datamunge_text_of("xyz"), datamunge_text_of("q"), &tr));
  CHECK(tr.match_count == 0 && tr.alignment_count == 3);
  CHECK(tr.alignments[0].text_byte == 'x' && tr.alignments[0].bad_character_shift == 1 && tr.alignments[0].comparisons == 1);
  datamunge_algorithms_BoyerMooreTrace_free(&tr);
  CHECK_OK(datamunge_algorithms_boyer_moore_trace(datamunge_text_of(""), datamunge_text_of(""), &tr));
  CHECK(tr.alignment_count == 0 && tr.tables.good_suffix_count == 1);
  datamunge_algorithms_BoyerMooreTrace_free(&tr);
  return check_finish();
}
