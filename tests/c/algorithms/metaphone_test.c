/* C tests for datamunge/algorithms/metaphone.h. */
#include "../check.h"

#include <datamunge/algorithms/metaphone.h>
#include <string.h>

static void key_is(const char* word, const char* expected) {
  datamunge_algorithms_MetaphoneAnalysis a;
  CHECK_OK(datamunge_algorithms_metaphone_analyze(word, strlen(word), &a));
  CHECK_STR(a.key, expected);
  datamunge_algorithms_MetaphoneAnalysis_free(&a);
}

int main(void) {
  key_is("Knight", "NT");
  key_is("Thompson", "0MPSN");
  key_is("comb", "KM");
  key_is("sign", "S"); /* silent final gn consumes the n */
  key_is("Xavier", "SFR");
  key_is("", "");

  datamunge_algorithms_MetaphoneAnalysis a;
  CHECK_OK(datamunge_algorithms_metaphone_analyze("Knight", 6, &a));
  CHECK_STR(a.normalized, "night");
  CHECK(a.onset_removed == 1 && a.consumed == 5 && a.emitted == 2);
  datamunge_algorithms_MetaphoneAnalysis_free(&a);

  datamunge_algorithms_MetaphoneTrace t;
  CHECK_OK(datamunge_algorithms_metaphone_trace("Bell", 4, 0, &t));
  CHECK(t.step_count == 4);
  CHECK_STR(t.steps[0].rule, "letter b context");
  CHECK_STR(t.steps[0].emitted, "b");
  CHECK_STR(t.steps[2].rule, "duplicate");
  CHECK_STR(t.analysis.key, "BL");
  CHECK(t.captured_entries == 4 + 4 + (4 + 2) + 2);
  const size_t exact = t.captured_entries;
  datamunge_algorithms_MetaphoneTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_metaphone_trace("Bell", 4, exact - 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Metaphone complete capture");
  CHECK(t.steps == NULL);

  size_t n = 0;
  const char* const* words = datamunge_algorithms_metaphone_demo_words(&n);
  CHECK(n == 12);
  CHECK_STR(words[0], "Knight");
  return check_finish();
}
