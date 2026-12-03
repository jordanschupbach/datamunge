/** @file locale_units_test.c
 *  @brief Units that format or parse numbers give identical results in the C locale and under
 *         de_DE (decimal ','): polynomial and tensor text, the shunting-yard, Pratt and formula
 *         number parsers. Skips (exit 77) when no de_DE locale is installed. */
#include <datamunge/algebra/polynomial.h>
#include <datamunge/algorithms/pratt_parser.h>
#include <datamunge/algorithms/shunting_yard.h>
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/linalg/tensor.h>
#include <datamunge/stats/formula.h>
#include <locale.h>
#include <stdio.h>
#include <string.h>

#include "../check.h"

enum { RESULTS = 8, RESULT_SIZE = 256 };

/** @brief Runs every unit and records its output as text in @p out. */
static void collect(char out[RESULTS][RESULT_SIZE]) {
  char* text = NULL;
  double v = 0;
  int k = 0;

  const double p[3] = {0.25, -1.5, 2.75};
  CHECK_OK(datamunge_algebra_polynomial_to_string(p, 3, &text));
  datamunge_text_snprintf(out[k++], RESULT_SIZE, "%s", text ? text : "(null)");
  datamunge_free(text);

  datamunge_linalg_Tensor* t = NULL;
  const size_t shape[1] = {3};
  const double values[3] = {0.5, -1.25, 1e-7};
  CHECK_OK(datamunge_linalg_Tensor_from_values(shape, 1, values, 3, &t));
  CHECK_OK(datamunge_linalg_Tensor_to_string(t, 10, &text));
  datamunge_text_snprintf(out[k++], RESULT_SIZE, "%s", text ? text : "(null)");
  datamunge_free(text);
  datamunge_linalg_Tensor_free(t);

  CHECK_OK(datamunge_algorithms_evaluate_rpn(datamunge_text_of("1.5 0.25 +"), &v));
  datamunge_text_snprintf(out[k++], RESULT_SIZE, "%a", v);
  /* ',' is never a decimal separator */
  CHECK_STATUS(datamunge_algorithms_evaluate_rpn(datamunge_text_of("1,5 2 +"), &v), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_text_snprintf(out[k++], RESULT_SIZE, "%s", datamunge_last_error());

  const datamunge_algorithms_PrattOptions defaults = {512, 1000000, 1000000};
  datamunge_algorithms_PrattRun run;
  CHECK_OK(datamunge_algorithms_pratt_run("2.5 * 0.5", 9, defaults, &run));
  datamunge_text_snprintf(out[k++], RESULT_SIZE, "%a", run.value);

  const datamunge_stats_ExprNode* root = NULL;
  CHECK_OK(datamunge_stats_expr_parse(datamunge_text_of("0.125"), &root));
  datamunge_text_snprintf(out[k++], RESULT_SIZE, "%a", root ? root->literal : -1.0);
  datamunge_stats_expr_free(root);

  char shortest[32];
  datamunge_text_format_double(2.0 / 3.0, shortest, sizeof shortest);
  datamunge_text_snprintf(out[k++], RESULT_SIZE, "%s", shortest);
  datamunge_text_snprintf(out[k++], RESULT_SIZE, "%.3e|%8.2f|%-6g|", 12345.678, -0.5, 0.75);
}

int main(void) {
  static char c_locale[RESULTS][RESULT_SIZE], german[RESULTS][RESULT_SIZE];
  setlocale(LC_NUMERIC, "C");
  collect(c_locale);
  CHECK_STR(c_locale[0], "2.75x^2 - 1.5x + 0.25");
  CHECK_STR(c_locale[2], "0x1.cp+0");
  CHECK_STR(c_locale[4], "0x1.4p+0");
  CHECK_STR(c_locale[5], "0x1p-3");
  CHECK_STR(c_locale[6], "0.6666666666666666");
  CHECK_STR(c_locale[7], "1.235e+04|   -0.50|0.75  |");
  CHECK(strstr(c_locale[1], "0.5") && strstr(c_locale[1], "-1.25") && strstr(c_locale[1], "1e-07"));
  if (!(setlocale(LC_NUMERIC, "de_DE.UTF-8") || setlocale(LC_NUMERIC, "de_DE.utf8") ||
        setlocale(LC_NUMERIC, "de_DE"))) {
    fprintf(stderr, "de_DE locale not installed; skipping\n");
    return check_failures ? check_finish() : 77;
  }
  collect(german);
  setlocale(LC_NUMERIC, "C");
  for (int i = 0; i < RESULTS; ++i) CHECK_STR(german[i], c_locale[i]);
  return check_finish();
}
