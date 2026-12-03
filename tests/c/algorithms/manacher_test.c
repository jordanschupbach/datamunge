/* C tests for datamunge/algorithms/manacher.h. */
#include "../check.h"

#include <datamunge/algorithms/manacher.h>
#include <stdint.h>

int main(void) {
  datamunge_algorithms_ManacherAnalysis a;
  CHECK_OK(datamunge_algorithms_manacher_analyze("forgeeksskeegfor", 16, &a));
  CHECK(a.longest.start == 3 && a.longest.length == 10);
  CHECK(a.radius_count == 35 && a.work.centers == 33);
  CHECK(a.radii[0] == 0 && a.radii[34] == 0);
  datamunge_algorithms_ManacherAnalysis_free(&a);
  CHECK(a.radii == NULL);

  CHECK_OK(datamunge_algorithms_manacher_analyze("", 0, &a));
  CHECK(a.longest.length == 0 && a.radius_count == 3 && a.work.centers == 1);
  datamunge_algorithms_ManacherAnalysis_free(&a);

  /* Leftmost tie and embedded NUL bytes. */
  CHECK_OK(datamunge_algorithms_manacher_analyze("ab\0\0cd", 6, &a));
  CHECK(a.longest.start == 2 && a.longest.length == 2);
  datamunge_algorithms_ManacherAnalysis_free(&a);
  CHECK_OK(datamunge_algorithms_manacher_analyze("abc", 3, &a));
  CHECK(a.longest.start == 0 && a.longest.length == 1);
  datamunge_algorithms_ManacherAnalysis_free(&a);

  datamunge_algorithms_ManacherTrace t;
  CHECK_OK(datamunge_algorithms_manacher_trace("aba", 3, 0, &t));
  CHECK(t.symbol_count == 9 && t.symbols[0] == 257 && t.symbols[1] == 256 && t.symbols[2] == 'a' && t.symbols[8] == 258);
  CHECK(t.center_count == 7 && t.comparison_count == t.analysis.work.comparisons);
  CHECK(t.captured_entries == 3 + 18 + t.center_count + t.comparison_count);
  CHECK(t.centers[0].mirror == SIZE_MAX && !t.centers[0].reused);
  CHECK(t.analysis.longest.length == 3);
  const size_t exact = t.captured_entries;
  datamunge_algorithms_ManacherTrace_free(&t);
  CHECK_OK(datamunge_algorithms_manacher_trace("aba", 3, exact, &t));
  datamunge_algorithms_ManacherTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_manacher_trace("aba", 3, exact - 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Manacher: capture quota");

  char label[16];
  CHECK_OK(datamunge_algorithms_manacher_symbol_label(256, label, sizeof label));
  CHECK_STR(label, "separator");
  CHECK_OK(datamunge_algorithms_manacher_symbol_label(257, label, sizeof label));
  CHECK_STR(label, "left guard");
  CHECK_OK(datamunge_algorithms_manacher_symbol_label(258, label, sizeof label));
  CHECK_STR(label, "right guard");
  CHECK_OK(datamunge_algorithms_manacher_symbol_label(10, label, sizeof label));
  CHECK_STR(label, "byte0x0A");
  CHECK_STATUS(datamunge_algorithms_manacher_symbol_label(259, label, sizeof label), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Manacher: symbol outside byte/tag domain");
  CHECK_STATUS(datamunge_algorithms_manacher_symbol_label(258, label, 4), DATAMUNGE_LENGTH_ERROR);
  return check_finish();
}
