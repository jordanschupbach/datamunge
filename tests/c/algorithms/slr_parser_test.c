/** @file slr_parser_test.c
 *  @brief C tests for SLR(1) construction and parsing. */
#include <datamunge/algorithms/slr_parser.h>
#include <string.h>
#include "../check.h"

static datamunge_text T(const char* s) {
  datamunge_text t = {s, strlen(s)};
  return t;
}

int main(void) {
  /* E -> E + T | T ; T -> T * F | F ; F -> ( E ) | id  (dragon book: 12 states) */
  const datamunge_text r0[3] = {T("E"), T("+"), T("T")}, r1[1] = {T("T")}, r2[3] = {T("T"), T("*"), T("F")},
                       r3[1] = {T("F")}, r4[3] = {T("("), T("E"), T(")")}, r5[1] = {T("id")};
  const datamunge_algorithms_Production g[6] = {{T("E"), r0, 3}, {T("E"), r1, 1}, {T("T"), r2, 3},
                                                {T("T"), r3, 1}, {T("F"), r4, 3}, {T("F"), r5, 1}};
  datamunge_algorithms_SLROptions o = datamunge_algorithms_SLROptions_default();
  datamunge_algorithms_SLRParser* p = NULL;
  CHECK_OK(datamunge_algorithms_SLRParser_create(g, 6, T("E"), &o, &p));
  CHECK(datamunge_algorithms_SLRParser_is_slr(p));
  CHECK(datamunge_algorithms_SLRParser_state_count(p) == 12);

  const datamunge_text ok[5] = {T("id"), T("+"), T("id"), T("*"), T("id")};
  datamunge_algorithms_SLRParseRun r;
  CHECK_OK(datamunge_algorithms_SLRParser_parse(p, ok, 5, true, &r));
  CHECK(r.accepted && r.consumed == 5 && r.step_count == r.actions && r.depths[0] == 1);
  CHECK(r.steps[0].action == DATAMUNGE_ALGORITHMS_SLR_SHIFT && r.steps[r.step_count - 1].action == DATAMUNGE_ALGORITHMS_SLR_ACCEPT);
  CHECK(r.steps[r.step_count - 1].lookahead.size == 1 && r.steps[r.step_count - 1].lookahead.data[0] == '$');
  CHECK(r.depths[r.depth_count - 1] == 2);
  datamunge_algorithms_SLRParseRun_free(&r);
  CHECK(r.steps == NULL);

  const datamunge_text bad[2] = {T("id"), T("id")};
  CHECK_OK(datamunge_algorithms_SLRParser_parse(p, bad, 2, false, &r));
  CHECK(!r.accepted && r.consumed == 1 && r.steps == NULL);
  datamunge_algorithms_SLRParseRun_free(&r);
  const datamunge_text end[1] = {T("$")};
  CHECK_OK(datamunge_algorithms_SLRParser_parse(p, end, 1, true, &r));
  CHECK(!r.accepted && r.actions == 0 && r.depth_count == 0);
  datamunge_algorithms_SLRParseRun_free(&r);

  datamunge_algorithms_SLRConstruction c;
  CHECK_OK(datamunge_algorithms_SLRParser_inspection(p, &c));
  CHECK(c.production_count == 7 && c.productions[0].lhs.size == 9 && c.state_count == 12 && c.conflicts == 0);
  CHECK(c.follow.count == 4 && c.first.count == 10 && c.selected_work > 0);
  /* FOLLOW(E) = { $, ), + } in byte order: "$" < ")" < "+" */
  size_t e = 0;
  while (e < c.follow.count && !(c.follow.keys[e].size == 1 && c.follow.keys[e].data[0] == 'E')) ++e;
  CHECK(e < c.follow.count && c.follow.offsets[e + 1] - c.follow.offsets[e] == 3);
  CHECK(c.follow.members[c.follow.offsets[e]].data[0] == '$' && c.follow.members[c.follow.offsets[e] + 2].data[0] == '+');
  CHECK(c.action_count > 0 && c.actions[0].state == 0);
  datamunge_algorithms_SLRConstruction_free(&c);

  datamunge_algorithms_SLRParser* q = NULL;
  CHECK_OK(datamunge_algorithms_SLRParser_clone(p, &q));
  CHECK(datamunge_algorithms_SLRParser_state_count(q) == 12);
  CHECK_OK(datamunge_algorithms_SLRParser_parse(q, ok, 5, false, &r));
  CHECK(r.accepted);
  datamunge_algorithms_SLRParseRun_free(&r);
  datamunge_algorithms_SLRParser_free(q);
  datamunge_algorithms_SLRParser_free(p);
  datamunge_algorithms_SLRParser_free(NULL);

  /* Ambiguous E -> E + E | id: conflicts, parsing refuses. */
  const datamunge_text a0[3] = {T("E"), T("+"), T("E")}, a1[1] = {T("id")};
  const datamunge_algorithms_Production amb[2] = {{T("E"), a0, 3}, {T("E"), a1, 1}};
  CHECK_OK(datamunge_algorithms_SLRParser_create(amb, 2, T("E"), &o, &p));
  CHECK(!datamunge_algorithms_SLRParser_is_slr(p));
  CHECK_STATUS(datamunge_algorithms_SLRParser_parse(p, ok, 1, false, &r), DATAMUNGE_LOGIC_ERROR);
  CHECK_STR(datamunge_last_error(), "SLR: conflicted table");
  datamunge_algorithms_SLRParser_free(p);

  CHECK_STATUS(datamunge_algorithms_SLRParser_create(g, 6, T("X"), &o, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SLR: undefined start");
  CHECK_STATUS(datamunge_algorithms_SLRParser_create(g, 6, T("$"), &o, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SLR: reserved/empty grammar symbol");
  o.max_states = 3;
  CHECK_STATUS(datamunge_algorithms_SLRParser_create(g, 6, T("E"), &o, &p), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SLR: states/items");
  o = datamunge_algorithms_SLROptions_default();
  o.max_construction_work = 5;
  CHECK_STATUS(datamunge_algorithms_SLRParser_create(g, 6, T("E"), &o, &p), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SLR: construction work");
  return check_finish();
}
