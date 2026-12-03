/** @file descartes_test.c
 *  @brief C tests for datamunge/algebra/descartes.h.
 */
#include "../check.h"

#include <datamunge/algebra/descartes.h>

int main(void) {
  /* (x - 1)(x - 2)(x + 3) = x^3 - 7x + 6: two sign changes, one for p(-x). */
  const double p[4] = {6.0, -7.0, 0.0, 1.0};
  CHECK(datamunge_algebra_descartes_sign_changes(p, 4) == 2);
  CHECK(datamunge_algebra_descartes_negative_root_bound(p, 4) == 1);
  /* x^2 + 1: no sign changes either way. */
  const double q[3] = {1.0, 0.0, 1.0};
  CHECK(datamunge_algebra_descartes_sign_changes(q, 3) == 0);
  CHECK(datamunge_algebra_descartes_negative_root_bound(q, 3) == 0);
  /* Alternating signs: x^3 - x^2 + x - 1 -> 3 and 0. */
  const double r[4] = {-1.0, 1.0, -1.0, 1.0};
  CHECK(datamunge_algebra_descartes_sign_changes(r, 4) == 3);
  CHECK(datamunge_algebra_descartes_negative_root_bound(r, 4) == 0);
  /* Zero polynomial, empty input and trailing zeros. */
  const double z[1] = {0.0};
  CHECK(datamunge_algebra_descartes_sign_changes(z, 1) == 0);
  CHECK(datamunge_algebra_descartes_sign_changes(NULL, 0) == 0);
  const double t[4] = {-1.0, 1.0, 0.0, 0.0};
  CHECK(datamunge_algebra_descartes_sign_changes(t, 4) == 1);
  CHECK(datamunge_algebra_descartes_negative_root_bound(t, 4) == 0);
  return check_finish();
}
