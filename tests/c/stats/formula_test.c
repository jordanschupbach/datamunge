/* C tests for stats/formula.h: parsing, resolution, factor coding and model matrices. */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/formula.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

/* y (numeric), x (numeric, one null), g (string factor a/b/c), w (numeric, positive). */
static const double y_values[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
static const double x_values[] = {0.0, 1.0, 2.0, 0.0, 4.0, 5.0};
static const unsigned char x_valid[] = {1, 1, 1, 0, 1, 1};
static const double w_values[] = {1.0, 10.0, 100.0, 1000.0, 0.5, 2.0};
static datamunge_text g_values[6];
static datamunge_text names[4];
static datamunge_dstruct_ColumnView columns[4];

static datamunge_stats_FormulaFrame make_frame(void) {
  const char* g[] = {"b", "a", "c", "a", "b", "c"};
  for (int i = 0; i < 6; ++i) g_values[i] = datamunge_text_of(g[i]);
  names[0] = datamunge_text_of("y");
  names[1] = datamunge_text_of("x");
  names[2] = datamunge_text_of("g");
  names[3] = datamunge_text_of("w");
  memset(columns, 0, sizeof columns);
  columns[0].size = 6;
  columns[0].numbers = y_values;
  columns[1].size = 6;
  columns[1].numbers = x_values;
  columns[1].valid = x_valid;
  columns[2].is_string = 1;
  columns[2].size = 6;
  columns[2].strings = g_values;
  columns[3].size = 6;
  columns[3].numbers = w_values;
  datamunge_stats_FormulaFrame f;
  f.nrows = 6;
  f.ncols = 4;
  f.names = names;
  f.columns = columns;
  f.first_row = 0;
  return f;
}

static void test_parse(void) {
  datamunge_stats_Formula f;
  CHECK_OK(datamunge_stats_formula_parse(datamunge_text_of(" y ~ a*b*c - a:b - 1"), &f));
  CHECK(text_is(f.response_name, "y"));
  CHECK(f.intercept_requested == 0);
  /* a*b*c = a, b, c, a:b, a:c, b:c, a:b:c; then a:b removed. */
  CHECK(f.term_count == 6);
  if (f.term_count == 6) {
    CHECK(text_is(f.terms[0], "a"));
    CHECK(text_is(f.terms[2], "c"));
    CHECK(text_is(f.terms[3], "a:c"));
    CHECK(text_is(f.terms[4], "b:c"));
    CHECK(text_is(f.terms[5], "a:b:c"));
  }
  CHECK(f.removed_count == 1 && text_is(f.removed_terms[0], "a:b"));
  datamunge_stats_Formula_free(&f);
  CHECK(f.storage == NULL);
  datamunge_stats_Formula_free(NULL);

  CHECK_STATUS(datamunge_stats_formula_parse(datamunge_text_of("no tilde"), &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Formula: missing '~' in \"no tilde\"");
  CHECK_STATUS(datamunge_stats_formula_parse(datamunge_text_of(" ~ x"), &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Formula: missing response variable before '~' in \" ~ x\"");
  CHECK_STATUS(datamunge_stats_formula_parse(datamunge_text_of("y ~ "), &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Formula: empty right-hand side in \"y ~ \"");
  CHECK_STATUS(datamunge_stats_formula_parse(datamunge_text_of("y ~ +"), &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Formula: no terms found in \"y ~ +\"");
  CHECK_STATUS(datamunge_stats_formula_parse(datamunge_text_of("y ~ x - x - 1"), &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Formula: model has no terms and no intercept in \"y ~ x - x - 1\"");
}

static void test_expr(void) {
  const datamunge_stats_ExprNode* root = NULL;
  CHECK_OK(datamunge_stats_expr_parse(datamunge_text_of("-(x + 1) ^ 2 / w"), &root));
  datamunge_stats_FormulaFrame frame = make_frame();
  double v = 0.0;
  /* Unary minus binds tighter than ^ here: (-(x+1))^2 / w at row 2 = 9 / 100. */
  CHECK_OK(datamunge_stats_expr_evaluate(root, &frame, 2, &v));
  CHECK_NEAR(v, 0.09, 1e-15);
  CHECK_OK(datamunge_stats_expr_evaluate(root, &frame, 3, &v)); /* x null -> NaN */
  CHECK(isnan(v));
  CHECK_STATUS(datamunge_stats_expr_evaluate(root, &frame, 6, &v), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "NullableColumn index out of range");
  datamunge_stats_expr_free(root);

  CHECK_OK(datamunge_stats_expr_parse(datamunge_text_of("2^3^2"), &root)); /* right-associative */
  CHECK_OK(datamunge_stats_expr_evaluate(root, &frame, 0, &v));
  CHECK(v == 512.0);
  datamunge_stats_expr_free(root);

  CHECK_STATUS(datamunge_stats_expr_parse(datamunge_text_of("x +"), &root), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Formula: unexpected end of I(x +) expression");
  CHECK_STATUS(datamunge_stats_expr_parse(datamunge_text_of("(x"), &root), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Formula: missing ')' in I((x) expression");
  CHECK_STATUS(datamunge_stats_expr_parse(datamunge_text_of("x $"), &root), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Formula: unexpected character in I(x $) at position 2");
  CHECK_STATUS(datamunge_stats_expr_parse(datamunge_text_of("$"), &root), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Formula: unexpected character '$' in I($) expression");
  CHECK_STATUS(datamunge_stats_expr_parse(datamunge_text_of(".."), &root), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "stod");
  CHECK(root == NULL);
  datamunge_stats_expr_free(NULL);
}

static datamunge_status resolve(const char* text, int kind, const datamunge_stats_FormulaContrast* contrasts,
                                size_t ncontrasts, datamunge_stats_DesignInfo* out) {
  datamunge_stats_FormulaFrame frame = make_frame();
  datamunge_stats_Formula f;
  datamunge_status s = datamunge_stats_formula_parse(datamunge_text_of(text), &f);
  if (s != DATAMUNGE_OK) return s;
  s = datamunge_stats_formula_resolve(&f, &frame, kind, 0, contrasts, ncontrasts, out);
  datamunge_stats_Formula_free(&f);
  return s;
}

static void test_resolve_and_build(void) {
  datamunge_stats_DesignInfo info;
  CHECK_OK(resolve("y ~ g * x + log(w) + poly(x, 2)", DATAMUNGE_STATS_RESPONSE_NUMERIC, NULL, 0, &info));
  CHECK(info.has_intercept == 1);
  /* g -> gb, gc; x; g:x -> gb:x, gc:x; log(w); poly(x,2)1, poly(x,2)2 */
  CHECK(info.column_count == 8);
  CHECK(info.coefficient_count == 9);
  if (info.coefficient_count == 9) {
    CHECK(text_is(info.coefficient_names[0], "(Intercept)"));
    CHECK(text_is(info.coefficient_names[1], "gb"));
    CHECK(text_is(info.coefficient_names[2], "gc"));
    CHECK(text_is(info.coefficient_names[4], "gb:x"));
    CHECK(text_is(info.coefficient_names[6], "log(w)"));
    CHECK(text_is(info.coefficient_names[8], "poly(x,2)2"));
  }
  CHECK(info.term_group_count == 5);
  CHECK(info.categorical_count == 1 && info.categorical_levels[0].level_count == 3);
  CHECK(text_is(info.term_groups[2].label, "g:x") && info.term_groups[2].column_index_count == 2);

  datamunge_stats_FormulaFrame frame = make_frame();
  double* x = NULL;
  double* y = NULL;
  size_t* rows = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_stats_DesignInfo_build_matrix(&info, &frame, 1, &x, &y, &rows, &n));
  CHECK(n == 5); /* row 3 has a null x */
  if (n == 5) {
    CHECK(rows[3] == 4 && y[3] == 5.0);
    /* Row 2: g = c, x = 2, w = 100. */
    const double* r = x + 2 * 9;
    CHECK(r[0] == 1.0 && r[1] == 0.0 && r[2] == 1.0 && r[3] == 2.0 && r[4] == 0.0 && r[5] == 2.0);
    CHECK_NEAR(r[6], log(100.0), 0.0);
    CHECK(r[7] == 2.0 && r[8] == 4.0);
  }
  datamunge_free(x);
  datamunge_free(y);
  datamunge_free(rows);

  /* Unseen levels and type checks. */
  datamunge_text g2[6];
  memcpy(g2, g_values, sizeof g2);
  g2[5] = datamunge_text_of("z");
  columns[2].strings = g2;
  CHECK_STATUS(datamunge_stats_formula_validate_levels(&frame, datamunge_text_of("LM::predict"),
                                                       info.categorical_levels, info.categorical_count),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(),
            "LM::predict: column 'g' has unseen level 'z' that was not present when the model was fit");
  datamunge_stats_DesignInfo_free(&info);
  datamunge_stats_DesignInfo_free(NULL);

  /* Sum coding: the last level is -1. */
  datamunge_stats_FormulaContrast sum = {datamunge_text_of("g"), DATAMUNGE_STATS_FACTOR_CONTRAST_SUM};
  CHECK_OK(resolve("y ~ g", DATAMUNGE_STATS_RESPONSE_NUMERIC, &sum, 1, &info));
  frame = make_frame();
  CHECK_OK(datamunge_stats_DesignInfo_build_matrix(&info, &frame, 0, &x, &y, &rows, &n));
  CHECK(n == 6 && y == NULL);
  if (n == 6) {
    CHECK(x[2 * 3 + 1] == -1.0 && x[2 * 3 + 2] == -1.0); /* row 2: c */
    CHECK(x[1 * 3 + 1] == 1.0 && x[1 * 3 + 2] == 0.0);   /* row 1: a */
  }
  datamunge_free(x);
  datamunge_free(rows);
  datamunge_stats_DesignInfo_free(&info);

  datamunge_stats_FormulaContrast bad = {datamunge_text_of("x"), DATAMUNGE_STATS_FACTOR_CONTRAST_SUM};
  CHECK_STATUS(resolve("y ~ g + x", DATAMUNGE_STATS_RESPONSE_NUMERIC, &bad, 1, &info), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Formula: invalid contrast for categorical predictor x");

  /* Classification: string response, no intercept. */
  CHECK_OK(resolve("g ~ . - y", DATAMUNGE_STATS_RESPONSE_CATEGORICAL, NULL, 0, &info));
  CHECK(info.has_intercept == 0 && info.column_count == 2);
  frame = make_frame();
  CHECK_OK(datamunge_stats_DesignInfo_build_classification_matrix(&info, &frame, &x, &rows, &n));
  CHECK(n == 5 && rows[4] == 5 && x[4 * 2 + 1] == 2.0);
  datamunge_free(x);
  datamunge_free(rows);
  datamunge_stats_DesignInfo_free(&info);
}

static void test_bspline_and_errors(void) {
  datamunge_stats_DesignInfo info;
  CHECK_OK(resolve("y ~ bs(w)", DATAMUNGE_STATS_RESPONSE_NUMERIC, NULL, 0, &info));
  CHECK(info.column_count == 5);
  CHECK(text_is(info.columns[0].name, "bs(w)[2]") && info.columns[0].bspline_component == 1);
  CHECK(info.columns[0].bspline == info.columns[4].bspline && info.columns[0].bspline->basis_size == 6);
  CHECK(info.columns[0].bspline->bases[0].knots[0] == 0.5 && info.columns[0].bspline->bases[0].knots[9] == 1000.0);
  datamunge_stats_FormulaFrame frame = make_frame();
  /* The basis partitions unity: dropped column 0 plus the five kept ones sum to 1. */
  double total = 0.0;
  for (size_t c = 0; c < 5; ++c) {
    double v = 0.0;
    int ok = 0;
    CHECK_OK(datamunge_stats_resolved_column_evaluate(&info.columns[c], &frame, 1, &v, &ok));
    CHECK(ok);
    total += v;
  }
  CHECK(total > 0.0 && total <= 1.0 + 1e-12);
  datamunge_stats_DesignInfo_free(&info);

  CHECK_STATUS(resolve("y ~ nope", 0, NULL, 0, &info), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Formula: unknown column: nope");
  CHECK_STATUS(resolve("y ~ log(g)", 0, NULL, 0, &info), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Formula: log() requires a numeric column, got categorical: g");
  CHECK_STATUS(resolve("y ~ log(x + w)", 0, NULL, 0, &info), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Formula: log() only accepts a single column name; use I(...) for expressions");
  CHECK_STATUS(resolve("y ~ poly(x, two)", 0, NULL, 0, &info), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Formula: poly() degree must be an integer literal");
  CHECK_STATUS(resolve("y ~ sin(x)", 0, NULL, 0, &info), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "Formula: unknown function: sin() (supported: I, bs, poly, log, log10, log2, sqrt, exp, abs)");
  CHECK_STATUS(resolve("y ~ bs(x, w, x, w, x)", 0, NULL, 0, &info), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Formula: bs() requires between 1 and 4 numeric column names");
  CHECK_STATUS(resolve("g ~ x", DATAMUNGE_STATS_RESPONSE_NUMERIC, NULL, 0, &info), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Formula: response column must be numeric: g");

  /* Domain errors are raised at evaluation time. */
  CHECK_OK(resolve("y ~ log(x)", 0, NULL, 0, &info));
  frame = make_frame();
  double* x = NULL;
  double* y = NULL;
  size_t* rows = NULL;
  size_t n = 0;
  CHECK_STATUS(datamunge_stats_DesignInfo_build_matrix(&info, &frame, 1, &x, &y, &rows, &n), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "log(x): non-positive value at row 0");
  CHECK(x == NULL && n == 0);
  /* A prediction frame without the column fails lazily like DataFrame::optional_double_at. */
  frame.ncols = 1;
  CHECK_STATUS(datamunge_stats_DesignInfo_build_matrix(&info, &frame, 0, &x, &y, &rows, &n), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "DataFrame missing column: x");
  frame.nrows = 0;
  CHECK_STATUS(datamunge_stats_DesignInfo_build_matrix(&info, &frame, 0, &x, &y, &rows, &n), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "DesignInfo::build_matrix: no complete rows remain after dropping missing values");
  datamunge_stats_DesignInfo_free(&info);
}

static void test_row_kernels(void) {
  /* Expression arithmetic. */
  CHECK(datamunge_stats_expr_apply(DATAMUNGE_STATS_EXPR_ADD, 1.5, 2.0) == 3.5);
  CHECK(datamunge_stats_expr_apply(DATAMUNGE_STATS_EXPR_SUBTRACT, 1.5, 2.0) == -0.5);
  CHECK(datamunge_stats_expr_apply(DATAMUNGE_STATS_EXPR_MULTIPLY, 1.5, 2.0) == 3.0);
  CHECK(datamunge_stats_expr_apply(DATAMUNGE_STATS_EXPR_DIVIDE, 3.0, 2.0) == 1.5);
  CHECK(datamunge_stats_expr_apply(DATAMUNGE_STATS_EXPR_POWER, 3.0, 2.0) == 9.0);
  CHECK(datamunge_stats_expr_apply(DATAMUNGE_STATS_EXPR_NEGATE, 3.0, 7.0) == -3.0);
  CHECK(datamunge_stats_expr_apply(DATAMUNGE_STATS_EXPR_LITERAL, 3.0, 7.0) == 0.0);

  /* Dummy coding: treatment and sum. */
  const datamunge_text a = datamunge_text_of("a"), b = datamunge_text_of("b"), c = datamunge_text_of("c");
  CHECK(datamunge_stats_formula_dummy_code(a, a, 0, b) == 1.0);
  CHECK(datamunge_stats_formula_dummy_code(b, a, 0, b) == 0.0);
  CHECK(datamunge_stats_formula_dummy_code(b, a, 1, b) == -1.0);
  CHECK(datamunge_stats_formula_dummy_code(c, a, 1, b) == 0.0);

  /* Functions. */
  const datamunge_text x = datamunge_text_of("x");
  double v = 0.0;
  CHECK_OK(datamunge_stats_formula_apply_function(datamunge_text_of("poly"), 3, x, 2.0, 0, &v));
  CHECK(v == 8.0);
  CHECK_OK(datamunge_stats_formula_apply_function(datamunge_text_of("log2"), 0, x, 8.0, 0, &v));
  CHECK(v == 3.0);
  CHECK_OK(datamunge_stats_formula_apply_function(datamunge_text_of("abs"), 0, x, -2.5, 0, &v));
  CHECK(v == 2.5);
  CHECK_STATUS(datamunge_stats_formula_apply_function(datamunge_text_of("sqrt"), 0, x, -1.0, 4, &v),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "sqrt(x): negative value at row 4");
  CHECK_STATUS(datamunge_stats_formula_apply_function(datamunge_text_of("log10"), 0, x, 0.0, 2, &v),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "log10(x): non-positive value at row 2");
  CHECK_STATUS(datamunge_stats_formula_apply_function(datamunge_text_of("sin"), 0, x, 1.0, 0, &v),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "ResolvedColumn::evaluate: unknown function sin");

  /* B-spline value: degree-1 hat functions on knots 0,0,1,2,2 (basis size 3). */
  const double knots[] = {0.0, 0.0, 1.0, 2.0, 2.0};
  const datamunge_fda_BSplineBasisView basis = {1, knots, 5, 3};
  const size_t stride = 1;
  const datamunge_stats_FormulaBSpline spline = {1, &basis, &stride, 3};
  const double p = 0.25;
  CHECK_OK(datamunge_stats_formula_bspline_value(&spline, &p, 1, 0, &v));
  CHECK_NEAR(v, 0.75, 1e-15);
  CHECK_OK(datamunge_stats_formula_bspline_value(&spline, &p, 1, 1, &v));
  CHECK_NEAR(v, 0.25, 1e-15);
  CHECK_OK(datamunge_stats_formula_bspline_value(&spline, &p, 1, 2, &v));
  CHECK(v == 0.0);
  CHECK_STATUS(datamunge_stats_formula_bspline_value(NULL, &p, 1, 0, &v), DATAMUNGE_LOGIC_ERROR);
  CHECK_STR(datamunge_last_error(), "ResolvedColumn::evaluate: missing B-spline basis");
  const double p2[2] = {0.25, 0.5};
  CHECK_STATUS(datamunge_stats_formula_bspline_value(&spline, p2, 2, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
}

int main(void) {
  test_parse();
  test_expr();
  test_resolve_and_build();
  test_bspline_and_errors();
  test_row_kernels();
  return check_finish();
}
