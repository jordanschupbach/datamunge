#include <datamunge/algorithms/recursive_descent_parser.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  const datamunge_text                        expression = datamunge_text_of(" -(2+3)*.5 + 10/2 ");
  datamunge_algorithms_RecursiveDescentResult trace = {0}, run = {0};
  CHECK_OK(datamunge_algorithms_recursive_descent_trace(expression, NULL, &trace));
  CHECK_OK(datamunge_algorithms_recursive_descent_run(expression, NULL, &run));
  CHECK(trace.value == 2.5 && trace.value == run.value && trace.calls == run.calls);
  CHECK(trace.max_depth == run.max_depth && trace.numbers == 5 && trace.binary_operations == 4);
  CHECK(trace.unary_operations == 1 && trace.groups == 1 && trace.n_nodes == 11);
  CHECK(
      trace.root == 10 &&
      trace.nodes[trace.root].kind == DATAMUNGE_ALGORITHMS_RECURSIVE_NODE_BINARY);
  CHECK(trace.nodes[trace.root].operation == '+' && trace.nodes[trace.root].value == 2.5);
  CHECK(run.root == SIZE_MAX && !run.nodes && run.n_nodes == 0);
  CHECK_STR(trace.expression, expression.data);
  datamunge_algorithms_RecursiveDescentResult_free(&run);

  datamunge_plot_Diagram* diagram = NULL;
  CHECK_OK(datamunge_algorithms_recursive_descent_diagram(
      expression, trace.nodes, trace.n_nodes, trace.root, trace.n_nodes, &diagram));
  char* svg = NULL;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK_CONTAINS(svg, "2.5");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  diagram = NULL;
  CHECK_STATUS(
      datamunge_algorithms_recursive_descent_diagram(
          expression, trace.nodes, trace.n_nodes, 0, trace.n_nodes, &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_algorithms_recursive_descent_diagram(
          expression, trace.nodes, trace.n_nodes, trace.root, trace.n_nodes - 1, &diagram),
      DATAMUNGE_LENGTH_ERROR);
  const size_t calls = trace.calls;
  datamunge_algorithms_RecursiveDescentResult_free(&trace);

  datamunge_algorithms_RecursiveDescentOptions options =
      datamunge_algorithms_RecursiveDescentOptions_default();
  options.max_calls = calls - 1;
  CHECK_STATUS(
      datamunge_algorithms_recursive_descent_trace(expression, &options, &trace),
      DATAMUNGE_LENGTH_ERROR);
  CHECK(!trace.nodes && !trace.expression);
  options.max_calls = calls;
  options.max_nodes = 1;
  CHECK_STATUS(
      datamunge_algorithms_recursive_descent_trace(expression, &options, &trace),
      DATAMUNGE_LENGTH_ERROR);
  double value = 0;
  CHECK_OK(datamunge_algorithms_recursive_descent_eval(datamunge_text_of("--.5+(4-1)/2"), &value));
  CHECK(value == 2);
  char long_decimal[302];
  memset(long_decimal, '0', sizeof long_decimal - 1);
  long_decimal[0]                       = '1';
  long_decimal[1]                       = '.';
  long_decimal[sizeof long_decimal - 1] = '\0';
  CHECK_OK(datamunge_algorithms_recursive_descent_eval(datamunge_text_of(long_decimal), &value));
  CHECK(value == 1);
  CHECK_STATUS(
      datamunge_algorithms_recursive_descent_eval(datamunge_text_n("1\0+2", 4), &value),
      DATAMUNGE_RUNTIME_ERROR);
  CHECK_STATUS(
      datamunge_algorithms_recursive_descent_eval(datamunge_text_of("1/0"), &value),
      DATAMUNGE_OVERFLOW);
  return check_finish();
}
