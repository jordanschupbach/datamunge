/* C tests for datamunge/stats/manifold_diagnostics.h. */
#include <datamunge/stats/manifold_diagnostics.h>

#include "../check.h"

#include <float.h>
#include <math.h>
#include <string.h>

static datamunge_text t(const char* s) {
  datamunge_text x;
  x.data = s;
  x.size = strlen(s);
  return x;
}

int main(void) {
  /* Points 0, 1, 2, 3 on a line: squared distances 1 (x3), 4 (x2), 9. */
  const double p[] = {0, 1, 2, 3};
  datamunge_stats_ManifoldDistanceScales s;
  CHECK_OK(datamunge_stats_manifold_distance_scales(datamunge_cmat_f64_of(p, 4, 1), 1, &s));
  CHECK(s.upper_median_squared == 4.0); /* sorted 1,1,1,4,4,9: index 3 */
  CHECK_NEAR(s.mean_squared, 20.0 / 6.0, 1e-15);
  CHECK(s.upper_median_neighbor_squared == 1.0);
  CHECK_OK(datamunge_stats_manifold_distance_scales(datamunge_cmat_f64_of(p, 4, 1), 3, &s));
  CHECK(s.upper_median_neighbor_squared == 9.0); /* farthest: 9, 4, 4, 9 -> upper median 9 */
  CHECK_STATUS(datamunge_stats_manifold_distance_scales(datamunge_cmat_f64_of(p, 4, 1), 4, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "manifold diagnostics: neighbor must be in [1,n)");
  CHECK_STATUS(datamunge_stats_manifold_distance_scales(datamunge_cmat_f64_of(p, 0, 1), 1, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "manifold diagnostics: empty matrix");
  const double huge[] = {0, DBL_MAX, -DBL_MAX};
  CHECK_STATUS(datamunge_stats_manifold_distance_scales(datamunge_cmat_f64_of(huge, 3, 1), 1, &s), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "manifold diagnostics: squared sum overflow");

  /* Two labelled groups {0, 1} and {2, 3}: within 4 * 0.25 = 1, between 2 * 1 + 2 * 1 = 4. */
  const datamunge_text labels[] = {t("a"), t("a"), t("b"), t("b")};
  datamunge_stats_EmbeddingSeparation e;
  CHECK_OK(datamunge_stats_embedding_separation(datamunge_cmat_f64_of(p, 4, 1), labels, 4, &e));
  CHECK(e.within == 1.0 && e.between == 4.0 && e.ratio == 4.0);
  const datamunge_text same[] = {t("x"), t("x"), t("x"), t("x")};
  CHECK_OK(datamunge_stats_embedding_separation(datamunge_cmat_f64_of(p, 4, 1), same, 4, &e));
  CHECK(e.between == 0.0 && e.ratio == 0.0);
  const double c[] = {1, 1, 1, 1};
  CHECK_OK(datamunge_stats_embedding_separation(datamunge_cmat_f64_of(c, 4, 1), labels, 4, &e));
  CHECK(e.within == 0 && isnan(e.ratio));
  CHECK_STATUS(datamunge_stats_embedding_separation(datamunge_cmat_f64_of(p, 4, 1), labels, 3, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "embedding separation: label alignment");
  const double bad[] = {0, NAN};
  CHECK_STATUS(datamunge_stats_embedding_separation(datamunge_cmat_f64_of(bad, 2, 1), labels, 2, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "manifold diagnostics: nonfinite coordinate");
  return check_finish();
}
