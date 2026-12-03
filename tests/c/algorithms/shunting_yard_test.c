/** @file shunting_yard_test.c
 *  @brief The C shunting-yard API: precedence, associativity, traces, RPN evaluation and errors. */
#include <datamunge/algorithms/shunting_yard.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  char* pf = NULL;
  CHECK_OK(datamunge_algorithms_shunting_yard_to_postfix(datamunge_text_of("3 + 4 * 2 / ( 1 - 5 ) ^ 2 ^ 3"), &pf));
  CHECK_STR(pf, "3 4 2 * 1 5 - 2 3 ^ ^ / +");
  datamunge_free(pf);

  datamunge_algorithms_ShuntingYardRun r;
  CHECK_OK(datamunge_algorithms_shunting_yard_run(datamunge_text_of("(1+2)*4"), datamunge_algorithms_ShuntingYardOptions_default(), 1, &r));
  CHECK_STR(r.postfix, "1 2 + 4 *");
  CHECK(r.value == 12 && r.tokens == 7 && r.operator_pops == 2);
  CHECK(r.conversion_size == 8);
  CHECK_STR(r.conversion[7].token, "flush");
  CHECK_STR(r.conversion[0].operators, "(");
  CHECK(r.evaluation_size == 5 && r.evaluation[4].stack_size == 1 && r.evaluation[4].stack[0] == 12);
  CHECK_STR(r.evaluation[2].token, "+");
  datamunge_algorithms_ShuntingYardRun_free(&r);
  datamunge_algorithms_ShuntingYardRun_free(NULL);

  double v = 0;
  CHECK_OK(datamunge_algorithms_evaluate_rpn(datamunge_text_of("2 3 2 ^ ^"), &v));
  CHECK(v == 512);
  CHECK_OK(datamunge_algorithms_evaluate_rpn(datamunge_text_of(" -1.5\t+2 * "), &v));
  CHECK(v == -3);
  CHECK_OK(datamunge_algorithms_shunting_yard_run(datamunge_text_of("2^3^2"), datamunge_algorithms_ShuntingYardOptions_default(), 0, &r));
  CHECK(r.value == 512 && r.conversion == NULL);
  datamunge_algorithms_ShuntingYardRun_free(&r);

  CHECK_STATUS(datamunge_algorithms_evaluate_rpn(datamunge_text_of("1 0 /"), &v), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "rpn: zero divisor");
  CHECK_STATUS(datamunge_algorithms_evaluate_rpn(datamunge_text_of("1 +"), &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rpn: operands");
  CHECK_STATUS(datamunge_algorithms_evaluate_rpn(datamunge_text_of("1 2"), &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rpn: final arity");
  CHECK_STATUS(datamunge_algorithms_evaluate_rpn(datamunge_text_of("1e5"), &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "parser: decimal token");
  CHECK_STATUS(datamunge_algorithms_shunting_yard_to_postfix(datamunge_text_of("(1"), &pf), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "parser: unmatched open");
  CHECK_STATUS(datamunge_algorithms_shunting_yard_to_postfix(datamunge_text_of("1 2"), &pf), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "parser: missing operator");
  CHECK_STATUS(datamunge_algorithms_shunting_yard_to_postfix(datamunge_text_of("2(3)"), &pf), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "parser: implicit product");
  CHECK_STATUS(datamunge_algorithms_shunting_yard_to_postfix(datamunge_text_of("1 + x"), &pf), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "parser: unknown character");
  CHECK_STATUS(datamunge_algorithms_shunting_yard_run(datamunge_text_of("10 ^ 400"), datamunge_algorithms_ShuntingYardOptions_default(), 0, &r),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "rpn: nonfinite result");
  datamunge_algorithms_ShuntingYardOptions o = {3, 0};
  CHECK_STATUS(datamunge_algorithms_shunting_yard_run(datamunge_text_of("1 + 2"), o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "parser: bytes");
  o.max_bytes = 0;
  o.max_history_values = 5;
  CHECK_STATUS(datamunge_algorithms_shunting_yard_run(datamunge_text_of("1 + 2"), o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "parser: history policy");
  return check_finish();
}
