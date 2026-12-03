/* C tests for datamunge/algorithms/bitap.h. */
#include <datamunge/algorithms/bitap.h>
#include <datamunge/base/alloc.h>

#include <string.h>

#include "../check.h"

int main(void) {
  const char* text = "the quick brown fox";
  long at = 0;
  CHECK_OK(datamunge_algorithms_bitap_search(text, strlen(text), "brown", 5, &at));
  CHECK(at == 10);
  CHECK_OK(datamunge_algorithms_bitap_search(text, strlen(text), "brawn", 5, &at));
  CHECK(at == -1);
  CHECK_OK(datamunge_algorithms_bitap_search(text, strlen(text), "", 0, &at));
  CHECK(at == 0);
  CHECK_OK(datamunge_algorithms_bitap_fuzzy_search(text, strlen(text), "brawn", 5, 1, &at));
  CHECK(at == 14); /* inclusive end of "brown" */

  datamunge_algorithms_BitapMatch* m = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_algorithms_bitap_matches("abab", 4, "ab", 2, 0, &m, &count));
  CHECK(count == 2 && m[0].begin == 0 && m[1].begin == 2 && m[1].end == 4);
  datamunge_free(m);
  CHECK_OK(datamunge_algorithms_bitap_matches("abcb", 4, "ab", 2, 1, &m, &count));
  CHECK(count == 2 && m[0].substitutions == 0 && m[1].substitutions == 1 && m[1].begin == 2); /* "ab", "cb" */
  datamunge_free(m);
  CHECK_OK(datamunge_algorithms_bitap_matches("xy", 2, "", 0, 0, &m, &count));
  CHECK(count == 3 && m[2].begin == 2 && m[2].end == 2);
  datamunge_free(m);
  char longp[64];
  memset(longp, 'a', sizeof longp);
  CHECK_STATUS(datamunge_algorithms_bitap_matches("a", 1, longp, 64, 0, &m, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bitap: pattern exceeds 63 bytes");
  CHECK_OK(datamunge_algorithms_bitap_search("a", 1, longp, 64, &at));
  CHECK(at == -1);

  datamunge_algorithms_BitapTrace t;
  CHECK_OK(datamunge_algorithms_bitap_trace("aab", 3, "ab", 2, 5, &t));
  CHECK(t.effective_budget == 2 && t.step_count == 3 && t.bytes_scanned == 3 && t.word_updates == 9);
  CHECK(t.steps[2].byte == 'b' && t.states[2 * 3 + 0] == 2); /* exact level accepts at the end */
  CHECK(t.match_count == 2 && t.matches[1].begin == 1 && t.matches[1].substitutions == 0);
  datamunge_algorithms_BitapTrace_free(&t);
  return check_finish();
}
