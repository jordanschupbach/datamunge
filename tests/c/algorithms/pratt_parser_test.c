/** @file pratt_parser_test.c
 *  @brief C tests for the Pratt evaluator (pratt_parser.h). */
#include <datamunge/algorithms/pratt_parser.h>
#include <string.h>

#include "../check.h"

static datamunge_status eval(const char* s, double* v) {
  const datamunge_algorithms_PrattOptions defaults = {512, 1000000, 1000000};
  datamunge_algorithms_PrattRun r;
  const datamunge_status st = datamunge_algorithms_pratt_run(s, strlen(s), defaults, &r);
  *v = r.value;
  return st;
}

int main(void) {
  double v = 0;
  CHECK_OK(eval("1 + 2 * 3", &v));
  CHECK(v == 7.0);
  CHECK_OK(eval("2 ^ 3 ^ 2", &v));
  CHECK(v == 512.0);
  CHECK_OK(eval("-2^2", &v));
  CHECK(v == 4.0);
  CHECK_OK(eval("(1 + 2) * .5", &v));
  CHECK(v == 1.5);
  CHECK_OK(eval("8 - 3 - 2", &v));
  CHECK(v == 3.0);

  datamunge_algorithms_PrattTrace t;
  CHECK_OK(datamunge_algorithms_pratt_trace("1+2", 3, (datamunge_algorithms_PrattOptions){0, 0, 0}, &t));
  CHECK(t.run.value == 3.0 && t.run.numbers == 2 && t.run.infix_operations == 1 && t.run.bytes_consumed == 3);
  /* Number 1, Binding '+', Number 2, Binding end (inner), Infix, Binding end (outer). */
  CHECK(t.event_count == 6);
  CHECK(t.events[0].kind == DATAMUNGE_ALGORITHMS_PRATT_NUMBER && t.events[0].value == 1.0);
  CHECK(t.events[1].kind == DATAMUNGE_ALGORITHMS_PRATT_BINDING && t.events[1].op == '+' && t.events[1].descend);
  CHECK(t.events[4].kind == DATAMUNGE_ALGORITHMS_PRATT_INFIX && t.events[4].lhs == 1.0 && t.events[4].rhs == 2.0);
  CHECK(t.events[5].op == 0 && !t.events[5].descend && t.run.binding_checks == 3);
  datamunge_algorithms_PrattTrace_free(&t);

  CHECK_STATUS(eval("1/0", &v), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "pratt nonfinite arithmetic");
  CHECK_STATUS(eval("(1", &v), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "pratt expected closing parenthesis");
  CHECK_STATUS(eval("1 2", &v), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "pratt trailing bytes");
  CHECK_STATUS(eval("*", &v), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "pratt expected decimal number");
  CHECK_STATUS(datamunge_algorithms_pratt_run("1\0", 2, (datamunge_algorithms_PrattOptions){0, 0, 0}, &t.run),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "pratt embedded NUL");
  CHECK_STATUS(datamunge_algorithms_pratt_run("((1))", 5, (datamunge_algorithms_PrattOptions){4, 0, 0}, &t.run),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "pratt depth cap");
  CHECK_STATUS(datamunge_algorithms_pratt_trace("1+2", 3, (datamunge_algorithms_PrattOptions){0, 0, 5}, &t),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "pratt trace cap");
  CHECK(t.events == NULL);
  return check_finish();
}
