/** @file earley_parser_test.c
 *  @brief C tests for the Earley recognizer (datamunge/algorithms/earley_parser.h). */
#include <datamunge/algorithms/earley_parser.h>

#include "../check.h"

/** @brief A text view of a literal.  @return The view. */
static datamunge_text t(const char* s) { return datamunge_text_of(s); }

int main(void) {
  /* S -> S "+" S | "a"  (ambiguous sums);  E -> (empty). */
  const datamunge_text sum[3] = {t("S"), t("+"), t("S")};
  const datamunge_text a[1] = {t("a")};
  const datamunge_algorithms_Production g[3] = {{t("S"), sum, 3}, {t("S"), a, 1}, {t("E"), NULL, 0}};
  const datamunge_text ok[5] = {t("a"), t("+"), t("a"), t("+"), t("a")};
  datamunge_algorithms_EarleyResult r;
  CHECK_OK(datamunge_algorithms_earley_recognize_work(g, 3, t("S"), ok, 5, &r));
  CHECK(r.accepted && r.column_count == 6);
  CHECK(r.chart_sizes[0] == 2); /* the two seeds */
  CHECK(r.work.unique_items == (uint64_t)(r.chart_sizes[0] + r.chart_sizes[1] + r.chart_sizes[2] + r.chart_sizes[3] +
                                          r.chart_sizes[4] + r.chart_sizes[5]));
  CHECK(r.work.insert_attempts == r.work.unique_items + r.work.duplicate_items);
  datamunge_algorithms_EarleyResult_free(&r);
  CHECK_OK(datamunge_algorithms_earley_recognize_work(g, 3, t("S"), ok, 4, &r));
  CHECK(!r.accepted);
  datamunge_algorithms_EarleyResult_free(&r);
  CHECK_OK(datamunge_algorithms_earley_recognize_work(g, 3, t("Z"), ok, 1, &r));
  CHECK(!r.accepted && r.chart_sizes[0] == 0);
  datamunge_algorithms_EarleyResult_free(&r);
  /* Nullable start accepts the empty word. */
  CHECK_OK(datamunge_algorithms_earley_recognize_work(g, 3, t("E"), NULL, 0, &r));
  CHECK(r.accepted && r.column_count == 1 && r.chart_sizes[0] == 1);
  datamunge_algorithms_EarleyResult_free(&r);
  datamunge_algorithms_EarleyResult_free(NULL);

  size_t base = 0;
  CHECK_OK(datamunge_algorithms_earley_trace_base_entries(g, 3, 5, &base));
  CHECK(base == 10 + 3 + 4 + 2);
  CHECK_STATUS(datamunge_algorithms_earley_trace_base_entries(g, 3, SIZE_MAX, &base), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Earley input or production indices exceed int");

  datamunge_algorithms_EarleyTrace tr;
  CHECK_OK(datamunge_algorithms_earley_trace(g, 3, t("S"), ok, 3, 0, &tr));
  CHECK(tr.accepted && tr.column_count == 4 && tr.offsets[4] == tr.work.unique_items);
  CHECK(tr.captured_entries == 6 + 3 + 4 + 2 + 2 * tr.offsets[4]);
  CHECK(tr.reasons[0].action == DATAMUNGE_ALGORITHMS_EARLEY_SEED && tr.reasons[0].first.column == SIZE_MAX);
  CHECK(tr.items[tr.offsets[1]].dot == 1 && tr.reasons[tr.offsets[1]].action == DATAMUNGE_ALGORITHMS_EARLEY_SCAN);
  datamunge_algorithms_EarleyTrace_free(&tr);
  CHECK_STATUS(datamunge_algorithms_earley_trace(g, 3, t("S"), ok, 3, 14, &tr), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Earley base capture cap exceeded");
  CHECK_STATUS(datamunge_algorithms_earley_trace(g, 3, t("S"), ok, 3, 20, &tr), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Earley unique-item capture cap exceeded");
  return check_finish();
}
