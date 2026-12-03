/** @file kmp_test.c
 *  @brief C tests for Knuth-Morris-Pratt search. */
#include <datamunge/algorithms/kmp.h>
#include <datamunge/base/alloc.h>
#include "../check.h"

static datamunge_text T(const char* s) {
  datamunge_text t = {s, strlen(s)};
  return t;
}

int main(void) {
  size_t pi[7];
  CHECK_OK(datamunge_algorithms_kmp_prefix_function(T("abacaba"), pi));
  const size_t expect[7] = {0, 0, 1, 0, 1, 2, 3};
  CHECK(memcmp(pi, expect, sizeof pi) == 0);

  size_t* m = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_kmp_search(T("aaaa"), T("aa"), &m, &n));
  CHECK(n == 3 && m[0] == 0 && m[1] == 1 && m[2] == 2);
  datamunge_free(m);
  CHECK_OK(datamunge_algorithms_kmp_search(T("abc"), T(""), &m, &n));
  CHECK(n == 0 && m == NULL);
  CHECK_OK(datamunge_algorithms_kmp_search(T("ab"), T("abc"), &m, &n));
  CHECK(n == 0);
  const char nul[] = {'x', 0, 'y', 0, 'y'};
  const datamunge_text tn = {nul, 5}, pn = {nul + 1, 2};
  CHECK_OK(datamunge_algorithms_kmp_search(tn, pn, &m, &n));
  CHECK(n == 2 && m[0] == 1 && m[1] == 3);
  datamunge_free(m);

  datamunge_algorithms_KMPSearchAnalysis a;
  CHECK_OK(datamunge_algorithms_kmp_search_analyze(T("abababa"), T("aba"), &a));
  CHECK(a.match_count == 3 && a.work.match_resets == 3 && a.work.prefix_comparisons == 2);
  datamunge_algorithms_KMPSearchAnalysis_free(&a);
  CHECK(a.matches == NULL);

  datamunge_algorithms_KMPSearchTrace t;
  CHECK_OK(datamunge_algorithms_kmp_search_trace(T("abab"), T("ab"), 1000000, &t));
  CHECK(t.prefix_size == 2 && t.match_count == 2 && t.matches[1] == 2);
  CHECK(t.comparison_count == t.work.prefix_comparisons + t.work.text_comparisons);
  CHECK(t.comparisons[0].phase == DATAMUNGE_ALGORITHMS_KMP_PREFIX && t.comparisons[0].site == DATAMUNGE_ALGORITHMS_KMP_EXTEND);
  /* 4 + 2 bytes + 2 table + comparisons + 2 matches */
  CHECK(t.captured_entries == 4 + 2 + 2 + t.comparison_count + 2);
  datamunge_algorithms_KMPSearchTrace_free(&t);
  CHECK(t.comparisons == NULL);
  CHECK_OK(datamunge_algorithms_kmp_search_trace(T("a"), T("ab"), 0, &t));
  CHECK(t.prefix_size == 0 && t.captured_entries == 3);
  datamunge_algorithms_KMPSearchTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_kmp_search_trace(T("abab"), T("ab"), 7, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "KMP trace quota");
  CHECK(t.prefix == NULL && t.matches == NULL);
  datamunge_algorithms_KMPSearchTrace_free(NULL);
  datamunge_algorithms_KMPSearchAnalysis_free(NULL);
  return check_finish();
}
