/* C tests for algorithms/polynomial_gf.h: closed-form values, invariants and error messages. */
#include <datamunge/algorithms/polynomial_gf.h>
#include <datamunge/base/alloc.h>
#include <string.h>

#include "../check.h"

typedef datamunge_algorithms_GFPoly poly;

static int same(const poly* f, const int64_t* expected, size_t n) {
  if (f->size != n) return 0;
  for (size_t i = 0; i < n; ++i)
    if (f->coefficients[i] != expected[i]) return 0;
  return 1;
}

static int same_array(const int64_t* got, size_t got_n, const int64_t* expected, size_t n) {
  if (got_n != n) return 0;
  for (size_t i = 0; i < n; ++i)
    if (got[i] != expected[i]) return 0;
  return 1;
}

static void test_arithmetic(void) {
  poly r = {NULL, 0};
  const int64_t f1[] = {-1, 7, 0}, e1[] = {4, 2};
  CHECK_OK(datamunge_algorithms_poly_normalize_gf(f1, 3, 5, &r));
  CHECK(same(&r, e1, 2));
  datamunge_algorithms_GFPoly_free(&r);

  const int64_t a[] = {4, 1}, b[] = {3, 1}, e2[] = {2, 2, 1};
  CHECK_OK(datamunge_algorithms_poly_multiply_gf(a, 2, b, 2, 5, &r));
  CHECK(same(&r, e2, 3));
  datamunge_algorithms_GFPoly_free(&r);
  CHECK_OK(datamunge_algorithms_poly_multiply_gf(NULL, 0, b, 2, 5, &r));
  CHECK(r.size == 0 && r.coefficients == NULL);

  const int64_t num[] = {4, 0, 1}, den[] = {4, 1}, e3[] = {1, 1};
  datamunge_algorithms_PolyDivMod qr;
  CHECK_OK(datamunge_algorithms_poly_divmod_gf(num, 3, den, 2, 5, &qr));
  CHECK(same(&qr.quotient, e3, 2));
  CHECK(qr.remainder.size == 0);
  datamunge_algorithms_PolyDivMod_free(&qr);

  const int64_t zero[] = {0, 5};
  CHECK_STATUS(datamunge_algorithms_poly_divmod_gf(num, 3, zero, 2, 5, &qr), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GF polynomial: zero divisor");
  CHECK_STATUS(datamunge_algorithms_poly_normalize_gf(num, 3, 4, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GF polynomial: modulus must be prime");
  CHECK_STATUS(datamunge_algorithms_poly_normalize_gf(num, 3, -7, &r), DATAMUNGE_INVALID_ARGUMENT);

  CHECK_OK(datamunge_algorithms_poly_gcd_gf(num, 3, den, 2, 5, &r));
  const int64_t e4[] = {4, 1};
  CHECK(same(&r, e4, 2));
  datamunge_algorithms_GFPoly_free(&r);
  CHECK_OK(datamunge_algorithms_poly_gcd_gf(NULL, 0, NULL, 0, 5, &r));
  CHECK(r.size == 0);

  int64_t value = -1;
  CHECK_OK(datamunge_algorithms_poly_evaluate_gf(num, 3, 1, 5, &value));
  CHECK(value == 0);
  CHECK_OK(datamunge_algorithms_poly_evaluate_gf(num, 3, -3, 5, &value)); /* 9+4 = 13 = 3 */
  CHECK(value == 3);
  const int64_t big[] = {INT64_MAX, INT64_MIN};
  CHECK_OK(datamunge_algorithms_poly_evaluate_gf(big, 2, INT64_MAX, 9223372036854775783LL, &value));
  CHECK(value >= 0 && value < 9223372036854775783LL);

  const int64_t d[] = {1, 2, 3}, e5[] = {2, 1};
  CHECK_OK(datamunge_algorithms_poly_derivative_gf(d, 3, 5, &r));
  CHECK(same(&r, e5, 2));
  datamunge_algorithms_GFPoly_free(&r);
  const int64_t xp[] = {0, 0, 0, 0, 0, 1}; /* x^5 over GF(5): derivative 5x^4 = 0 */
  CHECK_OK(datamunge_algorithms_poly_derivative_gf(xp, 6, 5, &r));
  CHECK(r.size == 0);

  bool flag = true;
  const int64_t sq[] = {1, 2, 1};
  CHECK_OK(datamunge_algorithms_poly_is_squarefree_gf(sq, 3, 5, &flag));
  CHECK(!flag);
  CHECK_OK(datamunge_algorithms_poly_is_squarefree_gf(NULL, 0, 5, &flag));
  CHECK(!flag);
  CHECK_OK(datamunge_algorithms_poly_is_squarefree_gf(num, 3, 5, &flag));
  CHECK(flag);
  const int64_t irr[] = {2, 0, 1};
  CHECK_OK(datamunge_algorithms_poly_is_irreducible_gf(irr, 3, 5, &flag));
  CHECK(flag);
  CHECK_OK(datamunge_algorithms_poly_is_irreducible_gf(num, 3, 5, &flag));
  CHECK(!flag);
  const int64_t konst[] = {3};
  CHECK_OK(datamunge_algorithms_poly_is_irreducible_gf(konst, 1, 5, &flag));
  CHECK(!flag);

  char* text = NULL;
  size_t size = 0;
  const int64_t s1[] = {4, 4, 4, 2, 1};
  CHECK_OK(datamunge_algorithms_poly_string_gf(s1, 5, 5, &text, &size));
  CHECK_STR(text, "x^4 + 2x^3 + 4x^2 + 4x + 4");
  CHECK(size == strlen(text));
  datamunge_free(text);
  CHECK_OK(datamunge_algorithms_poly_string_gf(num, 3, 5, &text, NULL));
  CHECK_STR(text, "x^2 + 4");
  datamunge_free(text);
  CHECK_OK(datamunge_algorithms_poly_string_gf(zero, 2, 5, &text, &size));
  CHECK_STR(text, "0");
  datamunge_free(text);
}

static void test_division_trace(void) {
  const int64_t a[] = {1, 0, 1}, b[] = {1, 1}, q[] = {6, 1}, r[] = {2};
  datamunge_algorithms_PolynomialDivisionTrace t;
  CHECK_OK(datamunge_algorithms_poly_divmod_gf_trace(a, 3, b, 2, 7, NULL, &t));
  CHECK(same(&t.result.quotient, q, 2));
  CHECK(same(&t.result.remainder, r, 1));
  CHECK(t.step_count == 2);
  CHECK(t.steps[0].shift == 1 && t.steps[1].shift == 0);
  CHECK(t.has_inverse && t.leading_inverse == 1);
  CHECK(t.coefficient_updates == 4);
  CHECK(same(&t.dividend, a, 3) && same(&t.divisor, b, 2));
  CHECK(t.steps[1].quotient.size == 2);
  datamunge_algorithms_PolynomialDivisionTrace_free(&t);
  CHECK(t.steps == NULL && t.step_count == 0);

  datamunge_algorithms_PolynomialDivisionOptions o = datamunge_algorithms_polynomial_division_default_options();
  CHECK(o.max_steps == 1000000 && o.max_trace_entries == 1000000);
  o.max_steps = 1;
  CHECK_STATUS(datamunge_algorithms_poly_divmod_gf_trace(a, 3, b, 2, 7, &o, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "polynomial division step cap");
  o.max_steps         = 0;
  o.max_trace_entries = 4;
  CHECK_STATUS(datamunge_algorithms_poly_divmod_gf_trace(a, 3, b, 2, 7, &o, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "polynomial division history cap");
  o.max_trace_entries = 6;
  CHECK_STATUS(datamunge_algorithms_poly_divmod_gf_trace(a, 3, b, 2, 7, &o, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "polynomial history cap");

  /* dividend shorter than divisor: no inverse, no steps */
  CHECK_OK(datamunge_algorithms_poly_divmod_gf_trace(b, 2, a, 3, 7, NULL, &t));
  CHECK(!t.has_inverse && t.step_count == 0 && same(&t.result.remainder, b, 2));
  datamunge_algorithms_PolynomialDivisionTrace_free(&t);
}

static void test_chien(void) {
  int64_t* roots = NULL;
  size_t n       = 0;
  const int64_t f[] = {4, 0, 1}, e[] = {1, 4};
  CHECK_OK(datamunge_algorithms_chien_search(f, 3, 5, &roots, &n));
  CHECK(same_array(roots, n, e, 2));
  datamunge_free(roots);

  const int64_t g[] = {6, 2, 1}, eg[] = {3, 2};
  datamunge_algorithms_ChienOptions o = {7, 0, 0};
  CHECK_OK(datamunge_algorithms_chien_search_with_options(g, 3, 7, &o, &roots, &n));
  CHECK(same_array(roots, n, eg, 2));
  datamunge_free(roots);
  o.max_points        = 0;
  o.max_term_products = 18;
  CHECK_OK(datamunge_algorithms_chien_search_with_options(g, 3, 7, &o, &roots, &n));
  CHECK(same_array(roots, n, eg, 2));
  datamunge_free(roots);
  o.max_term_products = 17;
  CHECK_STATUS(datamunge_algorithms_chien_search_with_options(g, 3, 7, &o, &roots, &n), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Chien search: complete term-product budget exceeded");
  o.max_term_products = 0;
  o.max_points        = 6;
  CHECK_STATUS(datamunge_algorithms_chien_search_with_options(g, 3, 7, &o, &roots, &n), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Chien search: complete field-point budget exceeded");
  o.max_points          = 0;
  o.max_generator_steps = 1;
  CHECK_STATUS(datamunge_algorithms_chien_search_with_options(g, 3, 7, &o, &roots, &n), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Chien search: generator step budget exhausted");

  /* zero polynomial: no roots */
  CHECK_OK(datamunge_algorithms_chien_search(NULL, 0, 7, &roots, &n));
  CHECK(n == 0 && roots == NULL);

  datamunge_algorithms_ChienTrace t;
  CHECK_OK(datamunge_algorithms_chien_search_trace(g, 3, 7, NULL, &t));
  CHECK(t.path == DATAMUNGE_ALGORITHMS_CHIEN_INCREMENTAL);
  CHECK(t.generator == 3);
  CHECK(same_array(t.roots, t.root_count, eg, 2));
  CHECK(t.generator_test_count > 0 && t.generator_tests[0].candidate == 2 && t.generator_tests[0].value == 1);
  CHECK(t.step_count == 6);
  const int64_t terms1[] = {6, 6, 2};
  CHECK(t.steps[1].point == 3 && same(&t.steps[1].terms, terms1, 3) && t.steps[1].value == 0 && t.steps[1].root);
  CHECK(t.final_point == 1 && same(&t.final_terms, g, 3));
  CHECK(t.zero_checked && t.zero_value == 6);
  const int64_t factors7[] = {2, 3};
  CHECK(same_array(t.generator_factors, t.generator_factor_count, factors7, 2));
  datamunge_algorithms_ChienTrace_free(&t);

  const int64_t h[] = {4, 3, 2, 1};
  CHECK_OK(datamunge_algorithms_chien_search_trace(h, 4, 13, NULL, &t));
  CHECK(t.work.field_points == 13 && t.work.term_products == 48);
  datamunge_algorithms_ChienTrace_free(&t);

  const int64_t lin[] = {2, 2}, root4[] = {4};
  CHECK_OK(datamunge_algorithms_chien_search_trace(lin, 2, 5, NULL, &t));
  CHECK(t.path == DATAMUNGE_ALGORITHMS_CHIEN_LINEAR && same_array(t.roots, t.root_count, root4, 1));
  CHECK(t.generator == 0 && t.step_count == 0 && t.work.field_points == 0 && t.work.linear_products > 0);
  datamunge_algorithms_ChienTrace_free(&t);

  const int64_t c[] = {3, 0};
  CHECK_OK(datamunge_algorithms_chien_search_trace(c, 2, 5, NULL, &t));
  CHECK(t.path == DATAMUNGE_ALGORITHMS_CHIEN_CONSTANT && t.root_count == 0);
  datamunge_algorithms_ChienTrace_free(&t);

  /* GF(2): generator one, both points checked */
  const int64_t x2[] = {0, 1, 1}, r2[] = {0, 1};
  CHECK_OK(datamunge_algorithms_chien_search_trace(x2, 3, 2, NULL, &t));
  CHECK(t.generator == 1 && same_array(t.roots, t.root_count, r2, 2) && t.generator_factor_count == 0);
  datamunge_algorithms_ChienTrace_free(&t);
}

/* Product of factors, compared to @p expected. */
static int product_is(const poly* factors, size_t n, int64_t p, const poly* expected) {
  poly acc = {NULL, 0};
  int64_t one = 1;
  if (datamunge_algorithms_poly_normalize_gf(&one, 1, p, &acc) != DATAMUNGE_OK) return 0;
  for (size_t i = 0; i < n; ++i) {
    poly next = {NULL, 0};
    if (datamunge_algorithms_poly_multiply_gf(acc.coefficients, acc.size, factors[i].coefficients, factors[i].size, p,
                                              &next) != DATAMUNGE_OK)
      return 0;
    datamunge_algorithms_GFPoly_free(&acc);
    acc = next;
  }
  const int ok = same(&acc, expected->coefficients, expected->size);
  datamunge_algorithms_GFPoly_free(&acc);
  return ok;
}

static void test_cantor_zassenhaus(void) {
  const int64_t f[] = {4, 4, 4, 2, 1};
  poly* factors = NULL;
  size_t n      = 0;
  CHECK_OK(datamunge_algorithms_cantor_zassenhaus(f, 5, 5, 0x9E3779B97F4A7C15ULL, &factors, &n));
  CHECK(n == 3);
  const poly fp = {(int64_t*)f, 5};
  CHECK(product_is(factors, n, 5, &fp));
  bool irreducible = false;
  for (size_t i = 0; i < n; ++i) {
    CHECK_OK(datamunge_algorithms_poly_is_irreducible_gf(factors[i].coefficients, factors[i].size, 5, &irreducible));
    CHECK(irreducible);
    CHECK(factors[i].coefficients[factors[i].size - 1] == 1);
  }
  datamunge_algorithms_GFPoly_array_free(factors, n);

  datamunge_algorithms_CantorZassenhausTrace t;
  CHECK_OK(datamunge_algorithms_cantor_zassenhaus_trace(f, 5, 5, NULL, &t));
  const int64_t bucket[] = {2, 2, 1}, residual[] = {2, 0, 1};
  CHECK(t.factor_count == 3 && t.leading_coefficient == 1 && t.modulus == 5);
  CHECK(t.work.distinct_degree_steps == 1 && t.distinct_degree_count == 1);
  CHECK(t.distinct_degree[0].degree == 1 && same(&t.distinct_degree[0].bucket, bucket, 3));
  CHECK(same(&t.residual, residual, 3));
  CHECK(t.squarefree_gcd.size == 1 && t.squarefree_gcd.coefficients[0] == 1);
  CHECK(t.options.seed == 0x9E3779B97F4A7C15ULL);
  CHECK(t.equal_degree_count == t.work.random_trials);
  CHECK(t.work.gcd_calls >= 2);
  datamunge_algorithms_CantorZassenhausTrace_free(&t);

  /* nonmonic input: factors rebuild the monic associate */
  const int64_t nm[] = {3, 0, 2}; /* 2x^2+3 = 2(x^2+4) = 2(x-1)(x+1) over GF(5) */
  const int64_t monic[] = {4, 0, 1};
  CHECK_OK(datamunge_algorithms_cantor_zassenhaus_trace(nm, 3, 5, NULL, &t));
  CHECK(t.leading_coefficient == 2 && same(&t.monic_input, monic, 3) && same(&t.input, nm, 3));
  CHECK(t.factor_count == 2 && t.equal_degree_count > 0 && t.equal_degree[t.equal_degree_count - 1].accepted);
  const poly mp = {(int64_t*)monic, 3};
  CHECK(product_is(t.factors, t.factor_count, 5, &mp));
  datamunge_algorithms_CantorZassenhausTrace_free(&t);

  /* constants: no factors, residual [1] */
  const int64_t k[] = {4};
  CHECK_OK(datamunge_algorithms_cantor_zassenhaus_trace(k, 1, 5, NULL, &t));
  CHECK(t.factor_count == 0 && t.residual.size == 1 && t.residual.coefficients[0] == 1);
  datamunge_algorithms_CantorZassenhausTrace_free(&t);

  CHECK_STATUS(datamunge_algorithms_cantor_zassenhaus(f, 5, 2, 1, &factors, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Cantor-Zassenhaus: odd prime required");
  CHECK_STATUS(datamunge_algorithms_cantor_zassenhaus(NULL, 0, 5, 1, &factors, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Cantor-Zassenhaus: zero polynomial");
  const int64_t rep[] = {1, 2, 1};
  CHECK_STATUS(datamunge_algorithms_cantor_zassenhaus(rep, 3, 5, 1, &factors, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Cantor-Zassenhaus: squarefree polynomial required");
  CHECK_STATUS(datamunge_algorithms_cantor_zassenhaus(f, 5, 9, 1, &factors, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GF polynomial: modulus must be prime");

  datamunge_algorithms_CantorZassenhausOptions o = datamunge_algorithms_cantor_zassenhaus_default_options();
  o.max_modular_products = 1;
  CHECK_STATUS(datamunge_algorithms_cantor_zassenhaus_with_options(f, 5, 5, &o, &factors, &n), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Cantor-Zassenhaus: modular-product budget exceeded");
  o.max_modular_products = 0;
  o.max_random_trials    = 1;
  const int64_t four_linears[] = {4, 0, 0, 0, 1}; /* x^4-1 = (x-1)(x+1)(x-2)(x+2): four linears */
  datamunge_status s = datamunge_algorithms_cantor_zassenhaus_with_options(four_linears, 5, 5, &o, &factors, &n);
  CHECK(s == DATAMUNGE_LENGTH_ERROR || s == DATAMUNGE_OK);
  if (s == DATAMUNGE_OK) datamunge_algorithms_GFPoly_array_free(factors, n);
  else CHECK_STR(datamunge_last_error(), "Cantor-Zassenhaus: random-trial budget exceeded");

  /* same seed, same factors (deterministic stream) */
  poly* again = NULL;
  size_t m    = 0;
  o           = datamunge_algorithms_cantor_zassenhaus_default_options();
  o.seed      = 0;
  CHECK_OK(datamunge_algorithms_cantor_zassenhaus_with_options(four_linears, 5, 5, &o, &factors, &n));
  CHECK_OK(datamunge_algorithms_cantor_zassenhaus(four_linears, 5, 5, 0x1234567ULL, &again, &m));
  CHECK(n == 4 && m == 4);
  for (size_t i = 0; i < n && i < m; ++i)
    CHECK(same(&factors[i], again[i].coefficients, again[i].size));
  datamunge_algorithms_GFPoly_array_free(factors, n);
  datamunge_algorithms_GFPoly_array_free(again, m);
}

int main(void) {
  test_arithmetic();
  test_division_trace();
  test_chien();
  test_cantor_zassenhaus();
  datamunge_algorithms_GFPoly_free(NULL);
  datamunge_algorithms_GFPoly_array_free(NULL, 3);
  datamunge_algorithms_PolyDivMod_free(NULL);
  datamunge_algorithms_PolynomialDivisionTrace_free(NULL);
  datamunge_algorithms_ChienTrace_free(NULL);
  datamunge_algorithms_CantorZassenhausTrace_free(NULL);
  return check_finish();
}
