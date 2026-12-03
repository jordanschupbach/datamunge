/** @file kabsch_test.c
 *  @brief C tests for Kabsch superposition. */
#include <datamunge/algorithms/kabsch.h>

#include "../check.h"

int main(void) {
  /* Target = 90 degree rotation about z of the source, shifted by (1, 2, 3). */
  const double src[12] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1};
  double tgt[12];
  for (int i = 0; i < 4; ++i) {
    tgt[3 * i] = -src[3 * i + 1] + 1;
    tgt[3 * i + 1] = src[3 * i] + 2;
    tgt[3 * i + 2] = src[3 * i + 2] + 3;
  }
  datamunge_algorithms_KabschResult r;
  CHECK_OK(datamunge_algorithms_kabsch(src, 4, tgt, 4, &r));
  CHECK_NEAR(r.rotation[0][1], -1, 1e-14);
  CHECK_NEAR(r.rotation[1][0], 1, 1e-14);
  CHECK_NEAR(r.rotation[2][2], 1, 1e-14);
  CHECK_NEAR(r.rotation[0][0], 0, 1e-14);
  CHECK_NEAR(r.translation[0], 1, 1e-14);
  CHECK_NEAR(r.translation[1], 2, 1e-14);
  CHECK_NEAR(r.translation[2], 3, 1e-14);
  CHECK_NEAR(r.rmsd, 0, 1e-14);

  datamunge_algorithms_KabschAnalysis a;
  CHECK_OK(datamunge_algorithms_kabsch_analyze(src, 4, tgt, 4, 0, &a));
  CHECK(a.n == 4 && a.result.rmsd == r.rmsd && a.source_scale == 1 && a.target_scale == 4);
  CHECK_NEAR(a.aligned[9], tgt[9], 1e-14);
  CHECK(a.residual_norms[3] < 1e-14 && a.eigen_residual < 1e-11 && a.eigen_gap > 0);
  CHECK_NEAR((double)(a.quaternion[0] * a.quaternion[0] + a.quaternion[3] * a.quaternion[3]), 1, 1e-14);
  datamunge_algorithms_KabschAnalysis_clear(&a);
  CHECK(a.aligned == NULL);

  CHECK_STATUS(datamunge_algorithms_kabsch(src, 4, tgt, 3, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Kabsch requires equal nonempty sets");
  CHECK_STATUS(datamunge_algorithms_kabsch_analyze(src, 4, tgt, 4, 3, &a), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Kabsch complete pair ceiling");
  double bad[12];
  for (int i = 0; i < 12; ++i) bad[i] = src[i];
  bad[5] = NAN;
  CHECK_STATUS(datamunge_algorithms_kabsch(bad, 4, tgt, 4, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Kabsch nonfinite coordinate");
  return check_finish();
}
