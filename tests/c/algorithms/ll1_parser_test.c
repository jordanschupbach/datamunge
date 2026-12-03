/** @file ll1_parser_test.c
 *  @brief C tests for datamunge/algorithms/ll1_parser.h. */
#include "../check.h"

#include <datamunge/algorithms/ll1_parser.h>

#define T(s) datamunge_text_of(s)

static size_t id(const datamunge_algorithms_LL1Build* b, const char* s) {
  for (size_t i = 0; i < b->symbol_count; ++i)
    if (datamunge_text_of(s).size == b->symbols[i].size &&
        (b->symbols[i].size == 0 || memcmp(b->symbols[i].data, s, b->symbols[i].size) == 0))
      return i;
  return (size_t)-1;
}

int main(void) {
  /* E -> T E'; E' -> + T E' | eps; T -> id | ( E ) */
  const datamunge_text r0[2] = {T("T"), T("E'")}, r1[3] = {T("+"), T("T"), T("E'")}, r3[1] = {T("id")},
                       r4[3] = {T("("), T("E"), T(")")};
  const datamunge_algorithms_Production ps[5] = {
      {T("E"), r0, 2}, {T("E'"), r1, 3}, {T("E'"), NULL, 0}, {T("T"), r3, 1}, {T("T"), r4, 3}};
  datamunge_algorithms_LL1Build b;
  CHECK_OK(datamunge_algorithms_ll1_build(ps, 5, T("E"), &b));
  CHECK(b.symbol_count == 9); /* "", $, (, ), +, E, E', T, id */
  CHECK(b.symbols[0].size == 0 && b.kinds[0] == DATAMUNGE_ALGORITHMS_LL1SYMBOLKIND_MARKER);
  CHECK(b.kinds[id(&b, "E")] == DATAMUNGE_ALGORITHMS_LL1SYMBOLKIND_NONTERMINAL);
  CHECK(b.kinds[id(&b, "id")] == DATAMUNGE_ALGORITHMS_LL1SYMBOLKIND_TERMINAL);
  const size_t ep = id(&b, "E'");
  CHECK(b.first_offsets[ep + 1] - b.first_offsets[ep] == 2); /* {"", +} */
  CHECK(b.first[b.first_offsets[ep]] == 0);
  CHECK(b.follow_offsets[ep + 1] - b.follow_offsets[ep] == 2); /* {$, )} */
  CHECK(b.conflict_count == 0 && b.table_count == 7);
  CHECK(b.work.conflicts == 0 && b.work.first_passes >= 2);

  /* parse with the text table */
  datamunge_text nts[3];
  datamunge_algorithms_LL1TextEntry cells[7];
  size_t k = 0;
  for (size_t s = 0; s < b.symbol_count; ++s)
    if (b.kinds[s] == DATAMUNGE_ALGORITHMS_LL1SYMBOLKIND_NONTERMINAL) nts[k++] = b.symbols[s];
  CHECK(k == 3);
  for (size_t i = 0; i < 7; ++i)
    cells[i] = (datamunge_algorithms_LL1TextEntry){b.symbols[b.table[i].nonterminal], b.symbols[b.table[i].lookahead],
                                                   b.table[i].production};
  const datamunge_text good[5] = {T("("), T("id"), T(")"), T("+"), T("id")}, bad[2] = {T("id"), T("id")};
  datamunge_algorithms_LL1ParseTrace t;
  CHECK_OK(datamunge_algorithms_ll1_parse(ps, 5, T("E"), nts, 3, cells, 7, 0, good, 5, 100000, 0, 0, &t));
  CHECK(t.analysis.accepted && t.analysis.status == DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_ACCEPTED);
  CHECK(t.analysis.consumed == 5 && t.analysis.remaining_stack == 1 && t.events == NULL);
  datamunge_algorithms_LL1ParseTrace_free(&t);
  CHECK_OK(datamunge_algorithms_ll1_parse(ps, 5, T("E"), nts, 3, cells, 7, 0, bad, 2, 100000, 1, 0, &t));
  CHECK(!t.analysis.accepted && t.analysis.status == DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_NO_ENTRY);
  CHECK(t.event_count == t.analysis.steps && t.events[0].action == DATAMUNGE_ALGORITHMS_LL1PARSEACTION_EXPAND);
  CHECK(t.events[0].before_count == 2 && t.stacks[t.events[0].before_offset].data[0] == '$');
  CHECK(t.events[t.event_count - 1].action == DATAMUNGE_ALGORITHMS_LL1PARSEACTION_REJECT);
  const size_t entries = t.captured_entries;
  datamunge_algorithms_LL1ParseTrace_free(&t);
  CHECK(t.stacks == NULL);
  CHECK_STATUS(datamunge_algorithms_ll1_parse(ps, 5, T("E"), nts, 3, cells, 7, 0, bad, 2, 100000, 1, entries - 1, &t),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "LL1 actual capture quota");
  CHECK_OK(datamunge_algorithms_ll1_parse(ps, 5, T("E"), nts, 3, cells, 7, 0, good, 5, 3, 0, 0, &t));
  CHECK(t.analysis.status == DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_STEP_LIMIT && t.analysis.steps == 3);
  datamunge_algorithms_LL1ParseTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_ll1_parse(ps, 5, T("E"), nts, 3, cells, 7, 1, good, 5, 10, 1, 0, &t),
               DATAMUNGE_LOGIC_ERROR);
  CHECK_STR(datamunge_last_error(), "LL1 tracing refuses conflicting table");
  const datamunge_text end[1] = {T("$")};
  CHECK_STATUS(datamunge_algorithms_ll1_parse(ps, 5, T("E"), nts, 3, cells, 7, 0, end, 1, 10, 0, 0, &t),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_ll1_parse(ps, 5, T("E"), nts, 3, cells, 7, 0, good, 5, (size_t)-1, 0, 0, &t),
               DATAMUNGE_LENGTH_ERROR);
  datamunge_algorithms_LL1Build_free(&b);
  datamunge_algorithms_LL1Build_free(NULL);

  /* left recursion conflicts: S -> S a | a */
  const datamunge_text l0[2] = {T("S"), T("a")}, l1[1] = {T("a")};
  const datamunge_algorithms_Production lr[2] = {{T("S"), l0, 2}, {T("S"), l1, 1}};
  CHECK_OK(datamunge_algorithms_ll1_build(lr, 2, T("S"), &b));
  CHECK(b.conflict_count == 1 && b.conflicts[0].retained == 0 && b.conflicts[0].incoming == 1);
  datamunge_algorithms_LL1Build_free(&b);

  /* validation */
  CHECK_STATUS(datamunge_algorithms_ll1_build(lr, 2, T("X"), &b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LL1 defined nonempty start required");
  const datamunge_text e1[1] = {T("$")};
  const datamunge_algorithms_Production badp[1] = {{T("S"), e1, 1}};
  CHECK_STATUS(datamunge_algorithms_ll1_build(badp, 1, T("S"), &b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LL1 epsilon must be empty rhs; reserved end marker");
  CHECK(b.symbols == NULL);
  return check_finish();
}
