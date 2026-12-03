/** @file packrat_parser_test.c
 *  @brief The C packrat recognizer: a^n b^n, memo reuse, lookahead, traces, validation and quotas. */
#include <datamunge/algorithms/packrat_parser.h>
#include <datamunge/base/alloc.h>

#include <string.h>

#include "../check.h"

#define T(s) datamunge_text_of(s)

int main(void) {
  /* S <- 'a' S 'b' / 'a' 'b' : nodes 0 choice, 1-2 seqs, 3-5 first seq, 6-7 second seq. */
  const datamunge_algorithms_PegNode anbn[8] = {
      {DATAMUNGE_ALGORITHMS_PEG_CHOICE, T(""), 1, 2}, {DATAMUNGE_ALGORITHMS_PEG_SEQ, T(""), 3, 3},
      {DATAMUNGE_ALGORITHMS_PEG_SEQ, T(""), 6, 2},    {DATAMUNGE_ALGORITHMS_PEG_LITERAL, T("a"), 0, 0},
      {DATAMUNGE_ALGORITHMS_PEG_REF, T("S"), 0, 0},   {DATAMUNGE_ALGORITHMS_PEG_LITERAL, T("b"), 0, 0},
      {DATAMUNGE_ALGORITHMS_PEG_LITERAL, T("a"), 0, 0}, {DATAMUNGE_ALGORITHMS_PEG_LITERAL, T("b"), 0, 0}};
  const datamunge_algorithms_PegRule rule = {T("S"), 0};
  datamunge_algorithms_PackratGrammar* g = NULL;
  CHECK_OK(datamunge_algorithms_PackratGrammar_create(&rule, 1, anbn, 8, T("S"),
                                                      datamunge_algorithms_PackratOptions_default(), &g));
  char* in = NULL;
  CHECK_OK(datamunge_algorithms_packrat_balanced_input(20, 1000000, &in));
  CHECK(strlen(in) == 40 && in[19] == 'a' && in[20] == 'b');
  datamunge_algorithms_PackratRun run;
  CHECK_OK(datamunge_algorithms_packrat_parse(g, T(in), &run, NULL));
  CHECK(run.accepted && run.completed && run.end == 40 && run.rule_evaluations == 21 && run.memo_hits == 0 && run.max_depth == 84);
  datamunge_free(in);
  CHECK_OK(datamunge_algorithms_packrat_parse(g, T("aab"), &run, NULL));
  CHECK(!run.accepted && !run.matched_prefix && run.completed);
  CHECK_OK(datamunge_algorithms_packrat_parse(g, T("abb"), &run, NULL));
  CHECK(!run.accepted && run.matched_prefix && run.end == 2);

  datamunge_algorithms_PackratTrace t;
  CHECK_OK(datamunge_algorithms_packrat_parse(g, T("ab"), &run, &t));
  CHECK(run.accepted && t.events_size > 0 && t.events[0].kind == DATAMUNGE_ALGORITHMS_PACKRAT_RULE_ENTER);
  CHECK(t.events[t.events_size - 1].kind == DATAMUNGE_ALGORITHMS_PACKRAT_RULE_EXIT && t.events[t.events_size - 1].end == 2);
  CHECK(t.memo_size == 2 && t.memo[0].position == 0 && t.memo[0].matched && t.memo[1].position == 1 && !t.memo[1].matched);
  CHECK(t.captured_entries == 2 + 3 + 2 * t.events_size + 2 * 2);
  datamunge_algorithms_PackratTrace_free(&t);
  datamunge_algorithms_PackratTrace_free(NULL);
  CHECK(datamunge_algorithms_PackratGrammar_rule_name(g, 0).size == 1);

  datamunge_algorithms_PackratOptions o = datamunge_algorithms_PackratOptions_default();
  datamunge_algorithms_PackratGrammar* shallow = NULL;
  o.max_recursion_depth = 6;
  CHECK_OK(datamunge_algorithms_PackratGrammar_create(&rule, 1, anbn, 8, T("S"), o, &shallow));
  CHECK_STATUS(datamunge_algorithms_packrat_parse(shallow, T("aaabbb"), &run, NULL), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "PEG: actual recursion depth quota");
  CHECK(!run.completed && run.max_depth == 6 && run.rule_evaluations >= 1);
  datamunge_algorithms_PackratGrammar_free(shallow);
  datamunge_algorithms_PackratGrammar_free(g);
  datamunge_algorithms_PackratGrammar_free(NULL);

  /* Left recursion: S <- S 'a'. */
  const datamunge_algorithms_PegNode left[3] = {{DATAMUNGE_ALGORITHMS_PEG_SEQ, T(""), 1, 2},
                                                {DATAMUNGE_ALGORITHMS_PEG_REF, T("S"), 0, 0},
                                                {DATAMUNGE_ALGORITHMS_PEG_LITERAL, T("a"), 0, 0}};
  CHECK_OK(datamunge_algorithms_PackratGrammar_create(&rule, 1, left, 3, T("S"), datamunge_algorithms_PackratOptions_default(), &g));
  CHECK_STATUS(datamunge_algorithms_packrat_parse(g, T("aa"), &run, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "PEG: active-key left recursion unsupported");
  CHECK(t.events == NULL && t.events_size == 0);
  datamunge_algorithms_PackratGrammar_free(g);

  /* Validation. */
  CHECK_STATUS(datamunge_algorithms_PackratGrammar_create(&rule, 1, anbn, 8, T("X"), datamunge_algorithms_PackratOptions_default(), &g),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "PEG: defined nonempty start rule required");
  const datamunge_algorithms_PegNode undefined_ref[1] = {{DATAMUNGE_ALGORITHMS_PEG_REF, T("Q"), 0, 0}};
  CHECK_STATUS(datamunge_algorithms_PackratGrammar_create(&rule, 1, undefined_ref, 1, T("S"),
                                                          datamunge_algorithms_PackratOptions_default(), &g),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "PEG: reference must name a defined rule without children");
  const datamunge_algorithms_PegNode unknown[1] = {{42, T(""), 0, 0}};
  CHECK_STATUS(datamunge_algorithms_PackratGrammar_create(&rule, 1, unknown, 1, T("S"), datamunge_algorithms_PackratOptions_default(), &g),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "PEG: unknown operator");
  const datamunge_algorithms_PegRule dup[2] = {{T("S"), 0}, {T("S"), 0}};
  CHECK_STATUS(datamunge_algorithms_PackratGrammar_create(dup, 2, anbn, 8, T("S"), datamunge_algorithms_PackratOptions_default(), &g),
               DATAMUNGE_INVALID_ARGUMENT);
  o = datamunge_algorithms_PackratOptions_default();
  o.max_grammar_nodes = 7;
  CHECK_STATUS(datamunge_algorithms_PackratGrammar_create(&rule, 1, anbn, 8, T("S"), o, &g), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "PEG: actual work quota/count geometry");
  CHECK_STATUS(datamunge_algorithms_packrat_balanced_input(6, 10, &in), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "PEG fixture: complete2n byte quota");
  return check_finish();
}
