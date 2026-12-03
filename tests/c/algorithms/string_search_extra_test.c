/** @file string_search_extra_test.c
 *  @brief The C Horspool / Zhu-Takaoka / naive search API and the corpus comparison. */
#include <datamunge/algorithms/string_search_extra.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  size_t shifts[256];
  datamunge_algorithms_horspool_shifts(datamunge_text_of("abcab"), shifts);
  CHECK(shifts['a'] == 1 && shifts['b'] == 3 && shifts['c'] == 2 && shifts['z'] == 5);

  datamunge_algorithms_StringSearchScan s;
  datamunge_algorithms_HorspoolAlignment* al = NULL;
  size_t nal = 0;
  CHECK_OK(datamunge_algorithms_horspool_scan(datamunge_text_of("aaaa"), datamunge_text_of("aa"),
                                              (datamunge_algorithms_horspool_shifts(datamunge_text_of("aa"), shifts), shifts),
                                              &s, &al, &nal));
  CHECK(s.count == 3 && s.positions[1] == 1 && s.alignments == 3 && s.comparisons == 6);
  CHECK(nal == 3 && al[0].matched == 1 && al[0].shift == 1 && al[2].mismatch_index == 2);
  datamunge_free(al);
  datamunge_algorithms_StringSearchScan_free(&s);

  CHECK_OK(datamunge_algorithms_naive_scan(datamunge_text_of("abcabc"), datamunge_text_of("bc"), &s));
  CHECK(s.count == 2 && s.positions[0] == 1 && s.positions[1] == 4 && s.alignments == 5);
  datamunge_algorithms_StringSearchScan_free(&s);
  CHECK_OK(datamunge_algorithms_naive_scan(datamunge_text_of("abc"), datamunge_text_of(""), &s));
  CHECK(s.count == 0 && s.alignments == 0);

  static int digram[DATAMUNGE_ALGORITHMS_ZT_DIGRAM_SIZE];
  int suffix[3];
  CHECK_OK(datamunge_algorithms_zhu_takaoka_tables(datamunge_text_of("abc"), digram, suffix));
  CHECK(digram['z' * 256 + 'a'] == 2);   /* any byte before the first pattern byte */
  CHECK(digram['a' * 256 + 'b'] == 1);
  CHECK(digram['x' * 256 + 'y'] == 3);
  datamunge_algorithms_ZhuTakaoka zt = {datamunge_text_of("abc"), digram, suffix};
  datamunge_algorithms_ZhuTakaokaStep* steps = NULL;
  size_t nsteps = 0;
  CHECK_OK(datamunge_algorithms_ZhuTakaoka_scan(&zt, datamunge_text_of("xxabcxabc"), &s, &steps, &nsteps));
  CHECK(s.count == 2 && s.positions[0] == 2 && s.positions[1] == 6);
  CHECK(nsteps == s.alignments && steps[0].advance >= 1);
  datamunge_free(steps);
  datamunge_algorithms_StringSearchScan_free(&s);

  double table[3 * 4];
  CHECK_OK(datamunge_algorithms_ZhuTakaoka_digram_table(&zt, datamunge_text_of("ab"), table));
  CHECK(table[0] == 'a' && table[4 + 1] == 'b' && table[8 + 1] == 1);
  datamunge_algorithms_ZhuTakaoka short_zt = {datamunge_text_of("a"), NULL, NULL};
  CHECK_STATUS(datamunge_algorithms_ZhuTakaoka_digram_table(&short_zt, datamunge_text_of("ab"), table),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "digram_table: pattern must have at least two bytes");

  const datamunge_text texts[] = {datamunge_text_of("abab"), datamunge_text_of("bbb")};
  const datamunge_text pats[] = {datamunge_text_of("ab"), datamunge_text_of("b")};
  double out[6 * 6];
  CHECK_OK(datamunge_algorithms_string_search_comparison(texts, NULL, 2, pats, 2, out));
  for (int r = 0; r < 6; ++r) {
    CHECK(out[r] == 2);          /* records */
    CHECK(out[6 + r] == 7);      /* bytes */
    CHECK(out[30 + r] == 1);     /* agrees with naive */
  }
  CHECK(out[12] == 2 && out[13] == 2 && out[14] == 2); /* "ab" matches */
  CHECK(out[15] == 5);                                /* "b" matches */
  const uint8_t valid[] = {1, 0};
  CHECK_STATUS(datamunge_algorithms_string_search_comparison(texts, valid, 2, pats, 2, out), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
