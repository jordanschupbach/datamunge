/** @file poly_factor_gf_p_test.c
 *  @brief C tests for datamunge/algebra/poly_factor_gf_p.h. */
#include <datamunge/algebra/poly_factor_gf_p.h>

#include "../check.h"

static int poly_is(const datamunge_algebra_GfPoly* p, const long long* want, size_t n) {
  if (p->size != n) return 0;
  for (size_t i = 0; i < n; ++i)
    if (p->coeffs[i] != want[i]) return 0;
  return 1;
}

int main(void) {
  datamunge_algebra_GfPoly q, r, g;
  long long inv;

  CHECK(datamunge_algebra_gf_mod(-1, 5) == 4);
  CHECK(datamunge_algebra_gf_mod(12, 5) == 2);
  CHECK(datamunge_algebra_gf_degree(3) == 2);
  {
    const long long z[1] = {0};
    CHECK(datamunge_algebra_gf_is_zero(z, 1));
  }

  /* trim */
  {
    const long long a[4] = {1, 2, 0, 0};
    const long long want[2] = {1, 2};
    CHECK_OK(datamunge_algebra_gf_trim(a, 4, &g));
    CHECK(poly_is(&g, want, 2));
    datamunge_algebra_GfPoly_free(&g);
    CHECK(g.coeffs == NULL && g.size == 0);
    CHECK_OK(datamunge_algebra_gf_trim(NULL, 0, &g));
    CHECK(g.size == 1 && g.coeffs[0] == 0);
    datamunge_algebra_GfPoly_free(&g);
    datamunge_algebra_GfPoly_free(NULL);
  }

  /* inverse */
  CHECK_OK(datamunge_algebra_gf_mod_inverse(3, 7, &inv));
  CHECK(inv == 5);
  CHECK_STATUS(datamunge_algebra_gf_mod_inverse(2, 4, &inv), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "no inverse mod p (p is not prime, or the value is a multiple of p)");
  CHECK_STATUS(datamunge_algebra_gf_mod_inverse(2, 0, &inv), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "p must be nonzero");

  /* (x^2 + 1) / (x + 1) over GF(2): quotient x + 1, remainder 0 */
  {
    const long long a[3] = {1, 0, 1}, b[2] = {1, 1}, wq[2] = {1, 1}, wr[1] = {0};
    CHECK_OK(datamunge_algebra_gf_divmod(a, 3, b, 2, 2, &q, &r));
    CHECK(poly_is(&q, wq, 2) && poly_is(&r, wr, 1));
    datamunge_algebra_GfPoly_free(&q);
    datamunge_algebra_GfPoly_free(&r);
    const long long zero[1] = {0};
    CHECK_STATUS(datamunge_algebra_gf_divmod(a, 3, zero, 1, 2, &q, &r), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "division by the zero polynomial");
  }

  /* gcd((x+1)(x+2), (x+1)(x+3)) over GF(5) = x + 1 */
  {
    const long long a[3] = {2, 3, 1}, b[3] = {3, 4, 1}, want[2] = {1, 1};
    CHECK_OK(datamunge_algebra_gf_gcd(a, 3, b, 3, 5, &g));
    CHECK(poly_is(&g, want, 2));
    datamunge_algebra_GfPoly_free(&g);
  }

  /* (x+1)^2 = x^2 + 1 over GF(2); derivative of x^2+1 is 0 */
  {
    const long long a[2] = {1, 1}, want[3] = {1, 0, 1}, zero[1] = {0};
    CHECK_OK(datamunge_algebra_gf_mul(a, 2, a, 2, 2, &g));
    CHECK(poly_is(&g, want, 3));
    datamunge_algebra_GfPoly_free(&g);
    CHECK_OK(datamunge_algebra_gf_derivative(want, 3, 2, &g));
    CHECK(poly_is(&g, zero, 1));
    datamunge_algebra_GfPoly_free(&g);
    CHECK_STATUS(datamunge_algebra_gf_mul(NULL, 0, NULL, 0, 2, &g), DATAMUNGE_LENGTH_ERROR);
  }

  /* x * x mod (x^2 + 1) over GF(3) = -1 = 2 */
  {
    const long long x[2] = {0, 1}, m[3] = {1, 0, 1}, want[1] = {2};
    CHECK_OK(datamunge_algebra_gf_mul_x_mod(x, 2, m, 3, 3, &g));
    CHECK(poly_is(&g, want, 1));
    datamunge_algebra_GfPoly_free(&g);
  }

  /* square-free: (x+1)^2 (x+2) = x^3 + 4x^2 + 5x + 2 = x^3 + x^2 + 2x + 2 over GF(3) */
  {
    const long long fm[4] = {2, 2, 1, 1};
    datamunge_algebra_GfPolyList list;
    CHECK_OK(datamunge_algebra_gf_square_free(fm, 4, 3, &list));
    CHECK(list.count == 2);
    if (list.count == 2) {
      const long long w1[2] = {2, 1}, w2[2] = {1, 1};
      CHECK(poly_is(&list.polys[0], w1, 2) && list.multiplicities[0] == 1);
      CHECK(poly_is(&list.polys[1], w2, 2) && list.multiplicities[1] == 2);
    }
    datamunge_algebra_GfPolyList_free(&list);
    CHECK(list.polys == NULL && list.count == 0);
    datamunge_algebra_GfPolyList_free(NULL);
  }

  /* x^4 - 1 over GF(5) splits into four linear factors */
  {
    const long long f[5] = {-1, 0, 0, 0, 1};
    datamunge_algebra_GfPolyList list;
    int count = 0;
    CHECK_OK(datamunge_algebra_berlekamp_null_space((const long long[]){4, 0, 0, 0, 1}, 5, 5, &list));
    CHECK(list.count == 4 && list.multiplicities == NULL);
    if (list.count) CHECK(list.polys[0].size == 1 && list.polys[0].coeffs[0] == 1);
    datamunge_algebra_GfPolyList_free(&list);

    CHECK_OK(datamunge_algebra_berlekamp_factor(f, 5, 5, &list));
    CHECK(list.count == 4);
    for (size_t i = 0; i < list.count; ++i) CHECK(list.polys[i].size == 2 && list.polys[i].coeffs[1] == 1);
    datamunge_algebra_GfPolyList_free(&list);

    CHECK_OK(datamunge_algebra_berlekamp_factor_count(f, 5, 5, &count));
    CHECK(count == 4);
    CHECK_STATUS(datamunge_algebra_berlekamp_factor(f, 1, 5, &list), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "poly must have degree >= 1");
    CHECK_STATUS(datamunge_algebra_berlekamp_factor_count(f, 1, 5, &count), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "berlekamp_factor_count: degree must be >= 1");
    CHECK_STATUS(datamunge_algebra_berlekamp_factor(f, 5, 0, &list), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "p must be nonzero");
  }

  /* 3 (x+1)^2 (x^2 + 2) over GF(5), with x^2 + 2 irreducible mod 5 */
  {
    /* (x+1)^2 = x^2+2x+1; times (x^2+2) = x^4 + 2x^3 + 3x^2 + 4x + 2; times 3 = 3x^4 + 6x^3 + 9x^2 + 12x + 6 */
    const long long f[5] = {6, 12, 9, 6, 3};
    datamunge_algebra_GfFactorization fac;
    CHECK_OK(datamunge_algebra_factor_gf_p(f, 5, 5, &fac));
    CHECK(fac.leading == 3);
    CHECK(fac.factors.count == 2);
    if (fac.factors.count == 2) {
      const long long w1[2] = {1, 1}, w2[3] = {2, 0, 1};
      CHECK(poly_is(&fac.factors.polys[0], w1, 2) && fac.factors.multiplicities[0] == 2);
      CHECK(poly_is(&fac.factors.polys[1], w2, 3) && fac.factors.multiplicities[1] == 1);
    }
    datamunge_algebra_GfFactorization_free(&fac);
    datamunge_algebra_GfFactorization_free(NULL);
    const long long zero[2] = {5, 10};
    CHECK_STATUS(datamunge_algebra_factor_gf_p(zero, 2, 5, &fac), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "factor_gf_p: zero polynomial");
  }

  /* p-th powers: x^4 + 1 = (x+1)^4 over GF(2) */
  {
    const long long f[5] = {1, 0, 0, 0, 1};
    datamunge_algebra_GfFactorization fac;
    CHECK_OK(datamunge_algebra_factor_gf_p(f, 5, 2, &fac));
    CHECK(fac.factors.count == 1 && fac.factors.multiplicities[0] == 4);
    datamunge_algebra_GfFactorization_free(&fac);
  }

  /* counts: I_1 = p, I_2 = (p^2 - p)/2, I_6 over GF(2) = 9 */
  {
    double v = 0;
    CHECK_OK(datamunge_algebra_count_monic_irreducibles(7, 1, &v));
    CHECK(v == 7.0);
    CHECK_OK(datamunge_algebra_count_monic_irreducibles(3, 2, &v));
    CHECK(v == 3.0);
    CHECK_OK(datamunge_algebra_count_monic_irreducibles(2, 6, &v));
    CHECK(v == 9.0);
    CHECK_STATUS(datamunge_algebra_count_monic_irreducibles(2, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "count_monic_irreducibles: degree must be >= 1");
    CHECK(datamunge_algebra_expected_distinct_irreducible_factors(2, 1) == 1.0);
    CHECK(datamunge_algebra_expected_distinct_irreducible_factors(2, 0) == 0.0);
    /* n = 2 over GF(2): 2/2 + 1/4 = 1.25 */
    CHECK(datamunge_algebra_expected_distinct_irreducible_factors(2, 2) == 1.25);
  }

  return check_finish();
}
