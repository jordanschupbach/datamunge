/* C tests for algebra/square_free.h. */
#include <datamunge/algebra/square_free.h>

#include "../check.h"

int main(void) {
  /* (x - 1)^2 (x + 2) = x^3 - 3x + 2 */
  const double p[4] = {2, -3, 0, 1};
  /* (x - 1)^3 = x^3 - 3x^2 + 3x - 1 */
  const double cube[4] = {-1, 3, -3, 1};
  const double constant[1] = {5};
  datamunge_algebra_SquareFreeFactor* f = NULL;
  size_t count = 0;

  CHECK_OK(datamunge_algebra_square_free_factorization(p, 4, &f, &count));
  CHECK(count == 2);
  CHECK(f[0].multiplicity == 1 && f[0].factor_size == 2);
  CHECK_NEAR(f[0].factor[0], 2.0, 1e-12);
  CHECK_NEAR(f[0].factor[1], 1.0, 0.0);
  CHECK(f[1].multiplicity == 2 && f[1].factor_size == 2);
  CHECK_NEAR(f[1].factor[0], -1.0, 1e-12);
  datamunge_algebra_SquareFreeFactor_free_array(f, count);

  CHECK_OK(datamunge_algebra_square_free_factorization(cube, 4, &f, &count));
  CHECK(count == 1 && f[0].multiplicity == 3);
  CHECK_NEAR(f[0].factor[0], -1.0, 1e-12);
  datamunge_algebra_SquareFreeFactor_free_array(f, count);

  CHECK_OK(datamunge_algebra_square_free_factorization(constant, 1, &f, &count));
  CHECK(count == 0 && f == NULL);
  CHECK_OK(datamunge_algebra_square_free_factorization(NULL, 0, &f, &count));
  CHECK(count == 0 && f == NULL);
  datamunge_algebra_SquareFreeFactor_free_array(NULL, 0);
  return check_finish();
}
