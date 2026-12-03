/** @file knuth_bendix_test.c
 *  @brief C tests for Knuth-Bendix completion and rewriting. */
#include <datamunge/algorithms/knuth_bendix.h>
#include <datamunge/base/alloc.h>
#include "../check.h"

static datamunge_text T(const char* s) {
  datamunge_text t = {s, strlen(s)};
  return t;
}

int main(void) {
  /* commutative monoid on a, b with a^2 = 1: ba -> ab, aa -> "" */
  datamunge_algorithms_RewriteRule eq[] = {{{"ab", 2}, {"ba", 2}}, {{"aa", 2}, {"", 0}}};
  datamunge_algorithms_KnuthBendixResult r;
  CHECK_OK(datamunge_algorithms_knuth_bendix(eq, 2, 400, &r));
  CHECK(r.complete && r.rule_count == 2);
  CHECK(r.rule_count == 2 && memcmp(r.rules[0].lhs.data, "ba", 2) == 0 && memcmp(r.rules[0].rhs.data, "ab", 2) == 0);
  char* nf = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_kb_normal_form(T("babab"), r.rules, r.rule_count, &nf, &n));
  CHECK_STR(nf, "bbb");
  CHECK(n == 3);
  datamunge_free(nf);
  datamunge_algorithms_KnuthBendixResult_free(&r);
  CHECK(r.rules == NULL);

  CHECK_STATUS(datamunge_algorithms_knuth_bendix(eq, 2, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KB max_rules must be positive");
  CHECK_OK(datamunge_algorithms_knuth_bendix(eq, 2, 1, &r));
  CHECK(!r.complete && r.rule_count == 1);
  datamunge_algorithms_KnuthBendixResult_free(&r);

  datamunge_algorithms_RewriteRule bad[] = {{{"a", 1}, {"b", 1}}};
  CHECK_STATUS(datamunge_algorithms_kb_normal_form(T("a"), bad, 1, &nf, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KB requires strict shortlex rules");

  datamunge_algorithms_RewriteRule rules[] = {{{"aa", 2}, {"", 0}}, {{"ba", 2}, {"ab", 2}}};
  datamunge_algorithms_KBRewriteTrace t;
  CHECK_OK(datamunge_algorithms_kb_rewrite_trace(T("baa"), rules, 2, 1000000, &t));
  CHECK(t.step_count == 1 && t.steps[0].rule_index == 0 && t.steps[0].position == 1);
  CHECK(t.steps[0].before.size == 3 && t.steps[0].after.size == 1 && t.normal_form.size == 1);
  CHECK(t.captured_entries == 1 + 2 + 1);
  datamunge_algorithms_KBRewriteTrace_free(&t);
  CHECK(t.steps == NULL);
  CHECK_STATUS(datamunge_algorithms_kb_rewrite_trace(T("baa"), rules, 2, 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "KB trace quota");
  CHECK(t.steps == NULL && t.normal_form.data == NULL);
  datamunge_algorithms_KBRewriteTrace_free(NULL);
  datamunge_algorithms_KnuthBendixResult_free(NULL);
  return check_finish();
}
