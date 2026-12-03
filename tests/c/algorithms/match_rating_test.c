/* C tests for datamunge/algorithms/match_rating.h. */
#include "../check.h"

#include <datamunge/algorithms/match_rating.h>
#include <string.h>

int main(void) {
  datamunge_algorithms_MatchRatingCodexAnalysis c;
  CHECK_OK(datamunge_algorithms_match_rating_codex_analyze("Catherine", 9, &c));
  CHECK_STR(c.normalized, "CATHERINE");
  CHECK_STR(c.stripped, "CTHRN");
  CHECK_STR(c.codex, "CTHRN");
  datamunge_algorithms_MatchRatingCodexAnalysis_free(&c);
  CHECK_OK(datamunge_algorithms_match_rating_codex_analyze("Abcdfghjkl", 10, &c));
  CHECK_STR(c.codex, "ABCJKL");
  CHECK(c.codex_size == 6);
  datamunge_algorithms_MatchRatingCodexAnalysis_free(&c);
  CHECK_OK(datamunge_algorithms_match_rating_codex_analyze("o'  Neill", 9, &c));
  CHECK_STR(c.normalized, "ONEILL");
  CHECK_STR(c.codex, "ONL");
  datamunge_algorithms_MatchRatingCodexAnalysis_free(&c);

  datamunge_algorithms_MatchRatingAnalysis a;
  CHECK_OK(datamunge_algorithms_match_rating_analyze("Byrne", 5, "Boern", 5, &a));
  CHECK(a.result.comparable && a.result.min_rating == 4 && a.result.similarity == 5 && a.result.match);
  CHECK_STR(a.codex_a, "BYRN");
  CHECK_STR(a.codex_b, "BRN");
  CHECK_OK(datamunge_algorithms_match_rating_analyze("Al", 2, "Bcdfghjk", 8, &a));
  CHECK(!a.result.comparable && a.result.similarity == 0 && a.residual_a[0] == '\0');

  datamunge_algorithms_MatchRatingTrace t;
  CHECK_OK(datamunge_algorithms_match_rating_trace("Smith", 5, "Smyth", 5, 0, &t));
  CHECK(t.a.step_count == 5 && t.b.step_count == 5 && t.analysis.result.match);
  CHECK(t.captured_entries == t.a.captured_entries + t.b.captured_entries + t.cancellation_count +
                                  strlen(t.analysis.residual_a) + strlen(t.analysis.residual_b));
  const size_t exact = t.captured_entries;
  datamunge_algorithms_MatchRatingTrace_free(&t);
  CHECK_OK(datamunge_algorithms_match_rating_trace("Smith", 5, "Smyth", 5, exact, &t));
  datamunge_algorithms_MatchRatingTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_match_rating_trace("Smith", 5, "Smyth", 5, exact - 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "MRA complete capture");
  CHECK(t.a.steps == NULL);

  datamunge_algorithms_MatchRatingCodexTrace ct;
  CHECK_OK(datamunge_algorithms_match_rating_codex_trace("ab c", 4, 0, &ct));
  CHECK(ct.step_count == 4 && !ct.steps[2].alphabetic && ct.steps[3].kept);
  /* 4 input + 4 steps + (a: kept 2) + (b: kept 2) + (c: kept 2) + codex 3 */
  CHECK(ct.captured_entries == 4 + 4 + 6 + 3);
  datamunge_algorithms_MatchRatingCodexTrace_free(&ct);

  size_t n = 0;
  const datamunge_algorithms_MatchRatingPair* pairs = datamunge_algorithms_match_rating_demo_pairs(&n);
  CHECK(n == 12);
  CHECK_STR(pairs[0].first, "Byrne");
  CHECK_STR(pairs[11].second, "Wilson");
  return check_finish();
}
