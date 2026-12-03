/** @file levenshtein_test.c
 *  @brief C tests for Levenshtein distance. */
#include <datamunge/algorithms/levenshtein.h>
#include <stdint.h>
#include <string.h>
#include "../check.h"

static datamunge_text T(const char* s) {
  datamunge_text t = {s, strlen(s)};
  return t;
}

int main(void) {
  datamunge_algorithms_LevenshteinAnalysis a;
  CHECK_OK(datamunge_algorithms_levenshtein_analyze(T("kitten"), T("sitting"), &a));
  CHECK(a.distance == 3 && a.work.rows == 7 && a.work.cells == 42);
  CHECK_OK(datamunge_algorithms_levenshtein_analyze(T(""), T("abc"), &a));
  CHECK(a.distance == 3 && a.work.cells == 0);
  CHECK_OK(datamunge_algorithms_levenshtein_analyze(T("same"), T("same"), &a));
  CHECK(a.distance == 0 && a.work.equalities == 4);

  datamunge_algorithms_LevenshteinTrace t;
  CHECK_OK(datamunge_algorithms_levenshtein_trace(T("kitten"), T("sitting"), 0, &t));
  CHECK(!t.rows_are_a && t.rows == 8 && t.cols == 7 && t.table[7 * 7 + 6] == 3);
  CHECK(t.path_length == t.analysis.work.traceback_moves && t.path[0].row == 7 && t.path[0].column == 6);
  CHECK(t.path[t.path_length - 1].next_row == 0 && t.path[t.path_length - 1].next_column == 0);
  CHECK(t.captured_entries == 13 + 56 + t.path_length);
  datamunge_algorithms_LevenshteinTrace_free(&t);
  CHECK(t.table == NULL);
  CHECK_OK(datamunge_algorithms_levenshtein_trace(T("abc"), T("a"), 0, &t));
  CHECK(t.rows_are_a && t.analysis.distance == 2);
  datamunge_algorithms_LevenshteinTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_levenshtein_trace(T("kitten"), T("sitting"), 10, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Levenshtein conservative capture quota");
  datamunge_text huge = {"x", SIZE_MAX - 1};
  CHECK_STATUS(datamunge_algorithms_levenshtein_analyze(huge, T(""), &a), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Levenshtein complete geometry");
  datamunge_algorithms_LevenshteinTrace_free(NULL);
  return check_finish();
}
