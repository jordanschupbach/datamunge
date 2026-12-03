/** @file gauss_hermite_test.c
 *  @brief The C normal Gauss-Hermite rule: closed forms, moments and errors. */
#include <datamunge/stats/gauss_hermite.h>
#include <math.h>

#include "../check.h"

int main(void) {
  double z[10], w[10];
  CHECK_OK(datamunge_stats_normal_gauss_hermite(1, z, w));
  CHECK(z[0] == 0 && w[0] == 1);
  CHECK_OK(datamunge_stats_normal_gauss_hermite(2, z, w));
  CHECK_NEAR(z[1], 1.0, 1e-14); /* roots of He_2 = x^2 - 1 */
  CHECK(z[0] == -z[1] && w[0] == w[1]);
  CHECK_NEAR(w[0], 0.5, 1e-14);
  CHECK_OK(datamunge_stats_normal_gauss_hermite(3, z, w));
  CHECK(z[1] == 0);
  CHECK_NEAR(z[2], sqrt(3.0), 1e-14);
  CHECK_NEAR(w[1], 2.0 / 3.0, 1e-14);
  /* A 10-point rule integrates polynomials up to degree 19: E[Z^2]=1, E[Z^4]=3, E[Z^8]=105. */
  CHECK_OK(datamunge_stats_normal_gauss_hermite(10, z, w));
  double m0 = 0, m2 = 0, m4 = 0, m8 = 0;
  for (int i = 0; i < 10; ++i) {
    m0 += w[i];
    m2 += w[i] * z[i] * z[i];
    m4 += w[i] * pow(z[i], 4);
    m8 += w[i] * pow(z[i], 8);
    if (i) CHECK(z[i] > z[i - 1]);
  }
  CHECK_NEAR(m0, 1, 1e-14);
  CHECK_NEAR(m2, 1, 1e-12);
  CHECK_NEAR(m4, 3, 1e-11);
  CHECK_NEAR(m8, 105, 1e-8);
  CHECK_STATUS(datamunge_stats_normal_gauss_hermite(0, z, w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "normal_gauss_hermite: need at least one point");
  return check_finish();
}
