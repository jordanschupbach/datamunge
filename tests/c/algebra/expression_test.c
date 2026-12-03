/* C tests for algebra/expression.h: construction, sharing, evaluation, calculus, printing. */
#include <datamunge/algebra/expression.h>

#include <datamunge/base/alloc.h>
#include <locale.h>
#include <math.h>
#include <string.h>

#include "../check.h"

typedef datamunge_algebra_ExprNode N;

static N* var(const char* name) {
  N* n = NULL;
  CHECK_OK(datamunge_algebra_ExprNode_variable(datamunge_text_of(name), &n));
  return n;
}
static N* num(double v) {
  N* n = NULL;
  CHECK_OK(datamunge_algebra_ExprNode_constant(v, &n));
  return n;
}
/* Consumes a and b. */
static N* bin(datamunge_algebra_ExprOp op, N* a, N* b) {
  N* n = NULL;
  CHECK_OK(datamunge_algebra_ExprNode_binary(op, a, b, &n));
  datamunge_algebra_ExprNode_release(a);
  datamunge_algebra_ExprNode_release(b);
  return n;
}
/* Consumes a. */
static N* un(datamunge_algebra_ExprOp op, N* a) {
  N* n = NULL;
  CHECK_OK(datamunge_algebra_ExprNode_unary(op, a, &n));
  datamunge_algebra_ExprNode_release(a);
  return n;
}
static void check_text(const N* n, const char* expected) {
  char* s = NULL;
  size_t size = 0;
  CHECK_OK(datamunge_algebra_ExprNode_to_string(n, &s, &size));
  CHECK_STR(s, expected);
  CHECK(s && size == strlen(expected));
  datamunge_free(s);
}
static double eval_x(const N* n, double x) {
  datamunge_text name = datamunge_text_of("x");
  double out = NAN;
  CHECK_OK(datamunge_algebra_ExprNode_evaluate(n, &name, 1, &x, 1, &out, NULL));
  return out;
}

int main(void) {
  N *x = var("x"), *y = var("y");
  N *f, *g, *d, *s, *i;
  const N* unbound = (const N*)1;
  double out = 0;
  datamunge_text names[2];
  double values[2] = {2.0, 5.0};

  /* x^3 - 2x + 1 */
  datamunge_algebra_ExprNode_retain(x);
  datamunge_algebra_ExprNode_retain(x);
  f = bin(DATAMUNGE_ALGEBRA_EXPR_ADD,
          bin(DATAMUNGE_ALGEBRA_EXPR_SUB, bin(DATAMUNGE_ALGEBRA_EXPR_POW, x, num(3)),
              bin(DATAMUNGE_ALGEBRA_EXPR_MUL, num(2), x)),
          num(1));
  check_text(f, "(((x ^ 3) - (2 * x)) + 1)");
  CHECK(eval_x(f, 3.0) == 22.0);
  CHECK(datamunge_algebra_ExprNode_op(f) == DATAMUNGE_ALGEBRA_EXPR_ADD);
  CHECK(datamunge_algebra_ExprNode_right(datamunge_algebra_ExprNode_left(f)) != NULL);
  CHECK(datamunge_algebra_ExprNode_value(datamunge_algebra_ExprNode_right(f)) == 1.0);
  CHECK(datamunge_algebra_ExprNode_name(x).size == 1);

  CHECK_OK(datamunge_algebra_ExprNode_differentiate(f, datamunge_text_of("x"), &d));
  CHECK_OK(datamunge_algebra_ExprNode_simplify(d, &s));
  check_text(s, "((3 * (x ^ 2)) - 2)");
  datamunge_algebra_ExprNode_release(s);
  CHECK_OK(datamunge_algebra_ExprNode_simplify(d, &s));
  CHECK(eval_x(s, 2.0) == 10.0);
  CHECK(eval_x(d, 2.0) == 10.0);
  datamunge_algebra_ExprNode_release(s);
  datamunge_algebra_ExprNode_release(d);

  /* Simplification identities share untouched leaves. */
  datamunge_algebra_ExprNode_retain(x);
  g = bin(DATAMUNGE_ALGEBRA_EXPR_MUL, bin(DATAMUNGE_ALGEBRA_EXPR_ADD, x, num(0)), num(1));
  CHECK_OK(datamunge_algebra_ExprNode_simplify(g, &s));
  CHECK(s == x);
  datamunge_algebra_ExprNode_release(s);
  datamunge_algebra_ExprNode_release(g);
  g = bin(DATAMUNGE_ALGEBRA_EXPR_POW, un(DATAMUNGE_ALGEBRA_EXPR_SIN, num(0)), num(0));
  CHECK_OK(datamunge_algebra_ExprNode_simplify(g, &s));
  check_text(s, "1");
  datamunge_algebra_ExprNode_release(s);
  datamunge_algebra_ExprNode_release(g);

  /* Evaluation: bindings, first match wins, errors. */
  names[0] = datamunge_text_of("y");
  names[1] = datamunge_text_of("x");
  datamunge_algebra_ExprNode_retain(x);
  datamunge_algebra_ExprNode_retain(y);
  g = bin(DATAMUNGE_ALGEBRA_EXPR_DIV, x, y);
  CHECK_OK(datamunge_algebra_ExprNode_evaluate(g, names, 2, values, 2, &out, &unbound));
  CHECK(out == 2.5 && unbound == NULL);
  CHECK_STATUS(datamunge_algebra_ExprNode_evaluate(g, names, 2, values, 1, &out, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "names/values must be the same size");
  CHECK_STATUS(datamunge_algebra_ExprNode_evaluate(g, names, 1, values, 1, &out, &unbound), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "no binding provided for variable 'x'");
  CHECK(unbound == x);
  datamunge_algebra_ExprNode_release(g);
  /* A power evaluates its exponent first. */
  datamunge_algebra_ExprNode_retain(x);
  datamunge_algebra_ExprNode_retain(y);
  g = bin(DATAMUNGE_ALGEBRA_EXPR_POW, x, y);
  CHECK_STATUS(datamunge_algebra_ExprNode_evaluate(g, NULL, 0, NULL, 0, &out, &unbound), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(unbound == y);
  datamunge_algebra_ExprNode_release(g);

  /* Differentiation of a variable exponent fails. */
  datamunge_algebra_ExprNode_retain(x);
  datamunge_algebra_ExprNode_retain(x);
  g = bin(DATAMUNGE_ALGEBRA_EXPR_POW, x, x);
  CHECK_STATUS(datamunge_algebra_ExprNode_differentiate(g, datamunge_text_of("x"), &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "differentiation of a non-constant exponent is not supported");
  CHECK_STATUS(datamunge_algebra_ExprNode_integrate(g, datamunge_text_of("x"), &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Expr::integrate: integration of a non-constant exponent is not supported");
  datamunge_algebra_ExprNode_release(g);

  /* Integration: x * exp(x) by parts -> x e^x - e^x. */
  datamunge_algebra_ExprNode_retain(x);
  datamunge_algebra_ExprNode_retain(x);
  g = bin(DATAMUNGE_ALGEBRA_EXPR_MUL, x, un(DATAMUNGE_ALGEBRA_EXPR_EXP, x));
  CHECK_OK(datamunge_algebra_ExprNode_integrate(g, datamunge_text_of("x"), &i));
  CHECK_NEAR(eval_x(i, 1.5), 1.5 * exp(1.5) - exp(1.5), 1e-12);
  CHECK_NEAR(eval_x(i, 0.0), -1.0, 1e-15);
  datamunge_algebra_ExprNode_release(i);
  datamunge_algebra_ExprNode_release(g);
  /* sin(x) * cos(x) is unsupported, and the failure message is the product one. */
  datamunge_algebra_ExprNode_retain(x);
  datamunge_algebra_ExprNode_retain(x);
  g = bin(DATAMUNGE_ALGEBRA_EXPR_MUL, un(DATAMUNGE_ALGEBRA_EXPR_SIN, x), un(DATAMUNGE_ALGEBRA_EXPR_COS, x));
  CHECK_STATUS(datamunge_algebra_ExprNode_integrate(g, datamunge_text_of("x"), &i), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Expr::integrate: unsupported product of two var-dependent factors");
  datamunge_algebra_ExprNode_release(g);
  /* 1 / (2x + 1) -> log(2x + 1) / 2. */
  datamunge_algebra_ExprNode_retain(x);
  g = bin(DATAMUNGE_ALGEBRA_EXPR_DIV, num(1),
          bin(DATAMUNGE_ALGEBRA_EXPR_ADD, bin(DATAMUNGE_ALGEBRA_EXPR_MUL, num(2), x), num(1)));
  CHECK_OK(datamunge_algebra_ExprNode_integrate(g, datamunge_text_of("x"), &i));
  check_text(i, "((1 / 2) * log(((2 * x) + 1)))");
  datamunge_algebra_ExprNode_release(i);
  datamunge_algebra_ExprNode_release(g);
  /* Constant with respect to var: c * var. */
  CHECK_OK(datamunge_algebra_ExprNode_integrate(y, datamunge_text_of("x"), &i));
  check_text(i, "(y * x)");
  datamunge_algebra_ExprNode_release(i);

  /* Number formatting (%.6g, C locale even when another locale is active). */
  g = num(1234567.0);
  check_text(g, "1.23457e+06");
  datamunge_algebra_ExprNode_release(g);
  g = bin(DATAMUNGE_ALGEBRA_EXPR_ADD, num(-0.0), num(INFINITY));
  check_text(g, "(-0 + inf)");
  datamunge_algebra_ExprNode_release(g);
  if (setlocale(LC_NUMERIC, "de_DE.UTF-8") || setlocale(LC_NUMERIC, "de_DE")) {
    g = num(0.5);
    check_text(g, "0.5");
    datamunge_algebra_ExprNode_release(g);
    setlocale(LC_NUMERIC, "C");
  }

  /* Names with NUL bytes keep their full length. */
  CHECK_OK(datamunge_algebra_ExprNode_variable(datamunge_text_n("a\0b", 3), &g));
  {
    char* text = NULL;
    size_t size = 0;
    CHECK_OK(datamunge_algebra_ExprNode_to_string(g, &text, &size));
    CHECK(size == 3 && memcmp(text, "a\0b", 3) == 0);
    datamunge_free(text);
  }
  datamunge_algebra_ExprNode_release(g);

  /* Invalid construction. */
  CHECK_STATUS(datamunge_algebra_ExprNode_unary(DATAMUNGE_ALGEBRA_EXPR_ADD, x, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algebra_ExprNode_binary(DATAMUNGE_ALGEBRA_EXPR_SIN, x, y, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algebra_ExprNode_binary(DATAMUNGE_ALGEBRA_EXPR_ADD, x, NULL, &g), DATAMUNGE_INVALID_ARGUMENT);

  /* A deep chain is released without recursion. */
  datamunge_algebra_ExprNode_retain(x);
  g = x;
  {
    int k, ok = 1;
    for (k = 0; k < 1000000 && ok; ++k) {
      N* next = NULL;
      ok = datamunge_algebra_ExprNode_unary(DATAMUNGE_ALGEBRA_EXPR_NEG, g, &next) == DATAMUNGE_OK;
      datamunge_algebra_ExprNode_release(g);
      g = next;
    }
    CHECK(ok && g != NULL);
  }
  datamunge_algebra_ExprNode_release(g);
  datamunge_algebra_ExprNode_release(NULL);

  datamunge_algebra_ExprNode_release(f);
  datamunge_algebra_ExprNode_release(x);
  datamunge_algebra_ExprNode_release(y);
  return check_finish();
}
