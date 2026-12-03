/** @file resultant_test.c
 *  @brief C tests for datamunge/algebra/resultant.h.
 */
#include "../check.h"

#include <datamunge/algebra/resultant.h>
#include <datamunge/base/alloc.h>

int main(void) {
  /* res(x - 1, x - 2) = (1 - 2) = -1 in the Sylvester convention det [[1,-1],[1,-2]]. */
  const double a[2] = {-1.0, 1.0}, b[2] = {-2.0, 1.0};
  double r = 0.0;
  CHECK_OK(datamunge_algebra_resultant(a, 2, b, 2, &r));
  CHECK_NEAR(r, -1.0, 1e-12);
  /* Common root -> zero. */
  const double c[3] = {2.0, -3.0, 1.0}; /* (x-1)(x-2) */
  CHECK_OK(datamunge_algebra_resultant(a, 2, c, 3, &r));
  CHECK(r == 0.0);
  /* Zero and constant inputs. */
  const double z[1] = {0.0}, k[1] = {3.0};
  CHECK_OK(datamunge_algebra_resultant(z, 1, c, 3, &r));
  CHECK(r == 0.0);
  CHECK_OK(datamunge_algebra_resultant(k, 1, c, 3, &r));
  CHECK(r == 9.0); /* 3^deg(c) */
  CHECK_OK(datamunge_algebra_resultant(c, 3, k, 1, &r));
  CHECK(r == 9.0);

  /* Discriminant of x^2 + bx + c is b^2 - 4c. */
  const double q[3] = {2.0, 5.0, 1.0};
  CHECK_OK(datamunge_algebra_discriminant(q, 3, &r));
  CHECK_NEAR(r, 17.0, 1e-12);
  const double sq[3] = {1.0, 2.0, 1.0}; /* (x+1)^2 */
  CHECK_OK(datamunge_algebra_discriminant(sq, 3, &r));
  CHECK_NEAR(r, 0.0, 1e-12);
  CHECK_OK(datamunge_algebra_discriminant(k, 1, &r));
  CHECK(r == 0.0);
  /* Cubic x^3 - x: discriminant -4p^3 - 27q^2 = 4. */
  const double cu[4] = {0.0, -1.0, 0.0, 1.0};
  CHECK_OK(datamunge_algebra_discriminant(cu, 4, &r));
  CHECK_NEAR(r, 4.0, 1e-12);

  double* mat = NULL;
  size_t size = 0;
  CHECK_OK(datamunge_algebra_sylvester_matrix(a, 2, c, 3, &mat, &size));
  CHECK(size == 3);
  /* rows: [1 -1 0], [0 1 -1], [1 -3 2] */
  const double expected[9] = {1, -1, 0, 0, 1, -1, 1, -3, 2};
  for (size_t i = 0; i < 9 && mat; ++i) CHECK(mat[i] == expected[i]);
  double det = 1.0;
  CHECK_OK(datamunge_algebra_determinant(mat, size, &det));
  CHECK_NEAR(det, 0.0, 1e-12);
  datamunge_free(mat);
  CHECK_OK(datamunge_algebra_sylvester_matrix(k, 1, k, 1, &mat, &size));
  CHECK(size == 0 && mat == NULL);
  CHECK_OK(datamunge_algebra_determinant(NULL, 0, &det));
  CHECK(det == 1.0);
  const double m2[4] = {0.0, 2.0, 3.0, 4.0};
  CHECK_OK(datamunge_algebra_determinant(m2, 2, &det));
  CHECK_NEAR(det, -6.0, 1e-12);
  return check_finish();
}
