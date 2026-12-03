/* C tests for datamunge/algorithms/context_free_grammar.h. */
#include "../check.h"

#include <datamunge/algorithms/context_free_grammar.h>
#include <datamunge/base/alloc.h>
#include <string.h>

static int is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  /* E -> E + T | T ; T -> id ; T -> ( E ) */
  const datamunge_text r0[3] = {datamunge_text_of("E"), datamunge_text_of("+"), datamunge_text_of("T")};
  const datamunge_text r1[1] = {datamunge_text_of("T")};
  const datamunge_text r2[1] = {datamunge_text_of("id")};
  const datamunge_text r3[3] = {datamunge_text_of("("), datamunge_text_of("E"), datamunge_text_of(")")};
  const datamunge_algorithms_Production p[5] = {{datamunge_text_of("E"), r0, 3},
                                                {datamunge_text_of("E"), r1, 1},
                                                {datamunge_text_of("T"), r2, 1},
                                                {datamunge_text_of("T"), r3, 3},
                                                {datamunge_text_of("T"), NULL, 0}};
  datamunge_text* s = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_cfg_nonterminals(p, 5, &s, &n));
  CHECK(n == 2 && is(s[0], "E") && is(s[1], "T"));
  datamunge_free(s);
  CHECK_OK(datamunge_algorithms_cfg_terminals(p, 5, &s, &n));
  CHECK(n == 4 && is(s[0], "(") && is(s[1], ")") && is(s[2], "+") && is(s[3], "id"));
  datamunge_free(s);
  CHECK(datamunge_algorithms_cfg_is_nonterminal(p, 5, datamunge_text_of("T")));
  CHECK(!datamunge_algorithms_cfg_is_nonterminal(p, 5, datamunge_text_of("id")));
  CHECK_OK(datamunge_algorithms_cfg_terminals(NULL, 0, &s, &n));
  CHECK(n == 0);
  datamunge_free(s);
  return check_finish();
}
