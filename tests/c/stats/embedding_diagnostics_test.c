/** @file embedding_diagnostics_test.c
 *  @brief The C Swiss roll fixture, group distances and absolute correlation. */
#include <datamunge/stats/embedding_diagnostics.h>
#include <math.h>

#include "../check.h"

int main(void) {
  double x[5], y[5], z[5], t[5], h[5];
  CHECK_OK(datamunge_stats_embedding_swiss_roll(5, 42, x, y, z, t, h));
  for (int i = 0; i < 5; ++i) {
    CHECK(t[i] >= 1.5 * 3.141592653589793 && t[i] < 4.5 * 3.141592653589793);
    CHECK(h[i] >= 0 && h[i] < 21 && y[i] == h[i]);
    CHECK_NEAR(hypot(x[i], z[i]), t[i], 1e-12);
  }
  double x2[5], y2[5], z2[5], t2[5], h2[5];
  CHECK_OK(datamunge_stats_embedding_swiss_roll(5, 42, x2, y2, z2, t2, h2));
  CHECK(t2[4] == t[4] && h2[0] == h[0]);
  CHECK_STATUS(datamunge_stats_embedding_swiss_roll(0, 42, x, y, z, t, h), DATAMUNGE_INVALID_ARGUMENT);

  const double pts[] = {0, 0, 3, 4, 0, 1};
  const datamunge_text labels[] = {datamunge_text_of("a"), datamunge_text_of("a"), datamunge_text_of("b")};
  datamunge_cmat_f64 m = {pts, 3, 2, 2, 1};
  double out[4];
  CHECK_OK(datamunge_stats_embedding_group_distances(m, labels, 3, out));
  CHECK(out[0] == 5 && out[2] == 1 && out[3] == 2);
  CHECK_NEAR(out[1], (1 + sqrt(18.0)) / 2, 1e-15);
  CHECK_STATUS(datamunge_stats_embedding_group_distances(m, labels, 2, out), DATAMUNGE_INVALID_ARGUMENT);

  const double a[] = {1, 2, 3}, b[] = {6, 4, 2}, c[] = {1, 1, 1};
  double r = 0;
  CHECK_OK(datamunge_stats_embedding_abs_correlation(a, 3, b, 3, &r));
  CHECK(r == 1);
  CHECK_OK(datamunge_stats_embedding_abs_correlation(a, 3, c, 3, &r));
  CHECK(isnan(r));
  CHECK_STATUS(datamunge_stats_embedding_abs_correlation(a, 3, b, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
