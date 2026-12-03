/* C tests for datamunge/algorithms/jaro_winkler.h */
#include "../check.h"
#include <datamunge/algorithms/jaro_winkler.h>

static datamunge_text T(const char* s) {
  datamunge_text t;
  t.data = s;
  t.size = strlen(s);
  return t;
}

int main(void) {
  double s = -1;
  datamunge_algorithms_JaroWinklerOptions none = {0, 0};
  datamunge_algorithms_JaroWinklerOptions few = {0, 3};
  datamunge_algorithms_JaroWinklerRun r;
  datamunge_algorithms_JaroWinklerTrace t;
  /* MARTHA / MARHTA: m = 6, t = 1 -> jaro = 17/18, winkler = 0.961111 */
  CHECK_OK(datamunge_algorithms_jaro_similarity(T("MARTHA"), T("MARHTA"), &s));
  CHECK_NEAR(s, 17.0 / 18.0, 1e-15);
  CHECK_OK(datamunge_algorithms_jaro_winkler_similarity(T("MARTHA"), T("MARHTA"), 0.1, &s));
  CHECK_NEAR(s, 0.9611111111111111, 1e-15);
  CHECK_OK(datamunge_algorithms_jaro_winkler_run(T("MARTHA"), T("MARHTA"), 0.1, none, &r));
  CHECK(r.matches == 6 && r.order_mismatches == 2 && r.prefix == 3 && r.window == 2);
  CHECK(r.work.prefix_byte_tests == 4 && r.work.order_byte_tests == 6);
  CHECK_OK(datamunge_algorithms_jaro_similarity(T(""), T(""), &s));
  CHECK(s == 1.0);
  CHECK_OK(datamunge_algorithms_jaro_similarity(T("a"), T(""), &s));
  CHECK(s == 0.0);
  CHECK_OK(datamunge_algorithms_jaro_similarity(T("abc"), T("xyz"), &s));
  CHECK(s == 0.0);
  CHECK_OK(datamunge_algorithms_jaro_winkler_trace(T("ab"), T("ab"), 0.25, none, &t));
  CHECK(t.run.winkler == 1.0 && t.first_size == 2 && strcmp(t.second, "ab") == 0);
  CHECK(t.event_count == 2 + 2 + 2);
  CHECK(t.events[0].phase == DATAMUNGE_ALGORITHMS_JARO_WINKLER_CANDIDATE && t.events[0].equal);
  CHECK(t.events[5].phase == DATAMUNGE_ALGORITHMS_JARO_WINKLER_PREFIX && t.events[5].first_index == 1);
  datamunge_algorithms_JaroWinklerTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_jaro_winkler_trace(T("ab"), T("ab"), 0.1, few, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Jaro actual event cap");
  CHECK_STATUS(datamunge_algorithms_jaro_winkler_similarity(T("a"), T("b"), 0.3, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Winkler finite scale in [0,.25] required");
  few.max_total_bytes = 3;
  CHECK_STATUS(datamunge_algorithms_jaro_winkler_run(T("ab"), T("ab"), 0.1, few, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Jaro complete input bytes");
  return check_finish();
}
