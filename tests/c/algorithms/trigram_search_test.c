/** @file trigram_search_test.c
 *  @brief The C trigram API: padded sets, case folding, Jaccard and stable ranking. */
#include <datamunge/algorithms/trigram_search.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  char* g = NULL;
  size_t n = 0;
  /* "A" -> "  a " -> {"  a", " a "} sorted. */
  CHECK_OK(datamunge_algorithms_trigrams(datamunge_text_of("A"), &g, &n));
  CHECK(n == 2 && memcmp(g, "  a", 3) == 0 && memcmp(g + 3, " a ", 3) == 0);
  datamunge_free(g);
  CHECK_OK(datamunge_algorithms_trigrams(datamunge_text_n(NULL, 0), &g, &n));
  CHECK(n == 1 && memcmp(g, "   ", 3) == 0);
  datamunge_free(g);
  /* Repeated trigrams are deduplicated: "aaaa" -> "  a"," aa","aaa","aa " (aaa twice). */
  CHECK_OK(datamunge_algorithms_trigrams(datamunge_text_of("aaaa"), &g, &n));
  CHECK(n == 4);
  datamunge_free(g);

  double s = 0;
  CHECK_OK(datamunge_algorithms_trigram_similarity(datamunge_text_of("cat"), datamunge_text_of("CAT"), &s));
  CHECK(s == 1.0);
  /* cat: "  c"," ca","cat","at "; cap: "  c"," ca","cap","ap " -> 2/6. */
  CHECK_OK(datamunge_algorithms_trigram_similarity(datamunge_text_of("cat"), datamunge_text_of("cap"), &s));
  CHECK_NEAR(s, 1.0 / 3.0, 1e-15);

  datamunge_text c[4];
  c[0] = datamunge_text_of("dog");
  c[1] = datamunge_text_of("cap");
  c[2] = datamunge_text_of("cat");
  c[3] = datamunge_text_of("cap");
  datamunge_algorithms_TrigramScore r[4];
  CHECK_OK(datamunge_algorithms_trigram_search(c, 4, datamunge_text_of("cat"), r));
  CHECK(r[0].index == 2 && r[0].score == 1.0);
  CHECK(r[1].index == 1 && r[2].index == 3 && r[3].index == 0);
  CHECK_OK(datamunge_algorithms_trigram_search(NULL, 0, datamunge_text_of("x"), NULL));
  return check_finish();
}
