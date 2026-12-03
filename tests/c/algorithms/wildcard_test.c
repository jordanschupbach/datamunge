/* C tests for algorithms/wildcard.h. */
#include <datamunge/algorithms/wildcard.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

#include <stdint.h>

static datamunge_text T(const char* s) { return datamunge_text_of(s); }
static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  datamunge_algorithms_WildcardMatchStats s;
  datamunge_algorithms_WildcardEvent* ev = NULL;
  datamunge_algorithms_WildcardSummary sum;
  unsigned char* dp = NULL;
  size_t n = 0;
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  const datamunge_text texts[3] = {{"abc", 3}, {"ac", 2}, {"xbc", 3}};

  CHECK(datamunge_algorithms_wildcard_match(T("abc"), T("a*c")));
  CHECK(datamunge_algorithms_wildcard_match(T("*ba"), T("*a")));
  CHECK(!datamunge_algorithms_wildcard_match(T("surname, Mr. Name"), T("Mr.*")));
  CHECK(datamunge_algorithms_wildcard_match(T(""), T("***")));
  CHECK(!datamunge_algorithms_wildcard_match(T("a"), T("")));
  CHECK(datamunge_algorithms_wildcard_match(datamunge_text_n("a\0b", 3), datamunge_text_n("a?b", 3)));

  datamunge_algorithms_wildcard_match_stats(T("aaaa"), T("*aab"), &s);
  CHECK(!s.matched);
  datamunge_algorithms_wildcard_match_stats(T("abc"), T("a*c"), &s);
  CHECK(s.matched && s.star_steps == 1 && s.retries == 1 && s.literal_tests == 3 && s.steps == 4);

  CHECK_OK(datamunge_algorithms_wildcard_match_trace(T("xaylmz"), T("x?y*z"), 100, &ev, &n));
  CHECK(n > 0 && ev[0].action == DATAMUNGE_ALGORITHMS_WILDCARD_LITERAL && ev[0].star == SIZE_MAX);
  CHECK(ev[n - 1].action == DATAMUNGE_ALGORITHMS_WILDCARD_ACCEPT);
  CHECK_STR(datamunge_algorithms_wildcard_action_name(ev[1].action), "question");
  datamunge_free(ev);
  CHECK_STATUS(datamunge_algorithms_wildcard_match_trace(T("xaylmz"), T("x?y*z"), 2, &ev, &n), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "wildcard_match_trace: event budget exceeded");
  CHECK(ev == NULL && n == 0);
  CHECK_STATUS(datamunge_algorithms_wildcard_match_trace(T("x"), T("x"), 0, &ev, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "wildcard_match_trace: zero event budget");

  CHECK_OK(datamunge_algorithms_wildcard_dp_table(T("abc"), T("a*c"), 1000, &dp, &n));
  CHECK(n == 16 && dp[0] == 1 && dp[15] == 1 && dp[1] == 0 && dp[4 + 1] == 1 && dp[4 + 2] == 1);
  datamunge_free(dp);
  CHECK_STATUS(datamunge_algorithms_wildcard_dp_table(T("abc"), T("a*c"), 15, &dp, &n), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "wildcard_dp_table: cell budget exceeded");
  CHECK_STATUS(datamunge_algorithms_wildcard_dp_table(T("abc"), T("a*c"), 0, &dp, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "wildcard_dp_table: zero cell budget");

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_algorithms_wildcard_dp_plot(&b, T("a c"), T("a\x01*"), 100));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(v.n_series == 3 + 3 + 3);
  CHECK(v.series[2].color.r == 220); /* rejected: red final marker */
  CHECK(text_is(v.series[4].label, "0x01"));
  CHECK(text_is(v.series[7].label, "space"));
  CHECK(!v.settings->show_grid && v.settings->x_max == 3.6);
  datamunge_plot_RPlot_free(plot);

  datamunge_algorithms_wildcard_summary(texts, 3, T("?bc"), &sum);
  CHECK(sum.evaluated == 3 && sum.matches == 2 && sum.text_bytes == 8);
  return check_finish();
}
