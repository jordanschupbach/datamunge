/* C tests for datamunge/algebra/factorization.h. */
#include <datamunge/algebra/factorization.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  datamunge_algebra_RealFactor* f = NULL;
  size_t n = 0;
  double lead = -1;
  /* 2 (x - 1)^2 (x^2 + 1) = 2x^4 - 4x^3 + 4x^2 - 4x + 2 */
  const double p[5] = {2, -4, 4, -4, 2};
  CHECK_OK(datamunge_algebra_factor_over_reals(p, 5, 1e-6, &f, &n, &lead));
  CHECK(lead == 2.0);
  CHECK(n == 2);
  {
    int saw_linear = 0, saw_quadratic = 0;
    for (size_t i = 0; i < n; ++i) {
      if (f[i].factor_size == 2) {
        saw_linear = 1;
        CHECK(f[i].multiplicity == 2);
        CHECK_NEAR(f[i].factor[0], -1.0, 1e-9);
        CHECK(f[i].factor[1] == 1.0);
      } else {
        saw_quadratic = 1;
        CHECK(f[i].factor_size == 3 && f[i].multiplicity == 1);
        CHECK_NEAR(f[i].factor[0], 1.0, 1e-9);
        CHECK_NEAR(f[i].factor[1], 0.0, 1e-9);
        CHECK(f[i].factor[2] == 1.0);
      }
    }
    CHECK(saw_linear && saw_quadratic);
  }
  datamunge_free(f);

  CHECK_OK(datamunge_algebra_factor_over_reals(NULL, 0, 1e-6, &f, &n, &lead));
  CHECK(n == 0 && f == NULL && lead == 0.0);
  {
    const double k[3] = {5, 0, 0};
    CHECK_OK(datamunge_algebra_factor_over_reals(k, 3, 1e-6, &f, &n, &lead));
    CHECK(n == 0 && lead == 5.0);
  }
  {
    /* (x - 2)(x + 3) = x^2 + x - 6 */
    const double q[3] = {-6, 1, 1};
    CHECK_OK(datamunge_algebra_factor_over_reals(q, 3, 1e-6, &f, &n, &lead));
    CHECK(n == 2 && lead == 1.0);
    for (size_t i = 0; i < n; ++i) {
      CHECK(f[i].factor_size == 2 && f[i].multiplicity == 1);
      CHECK(fabs(f[i].factor[0] + 2.0) < 1e-9 || fabs(f[i].factor[0] - 3.0) < 1e-9);
    }
    datamunge_free(f);
  }
  return check_finish();
}
