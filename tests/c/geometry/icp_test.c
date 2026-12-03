/** @file icp_test.c
 *  @brief C tests for datamunge/geometry/icp.h. */
#include "../check.h"

#include <datamunge/geometry/icp.h>

int main(void) {
  const datamunge_geometry_Point2D target[4] = {{0, 0}, {2, 0}, {2, 1}, {0, 1}};
  datamunge_geometry_Point2D source[4];
  for (int i = 0; i < 4; ++i) {
    source[i].x = target[i].x + 0.1;
    source[i].y = target[i].y - 0.05;
  }
  datamunge_geometry_IcpRun r;
  CHECK_OK(datamunge_geometry_icp_run(source, 4, target, 4, 100, 1e-14, NULL, &r));
  CHECK_NEAR(r.result.translation.x, -0.1, 1e-12);
  CHECK_NEAR(r.result.translation.y, 0.05, 1e-12);
  CHECK_NEAR(r.result.angle, 0.0, 1e-12);
  CHECK(r.result.rmse < 1e-12);
  CHECK(r.stop == DATAMUNGE_GEOMETRY_ICP_PRE_UPDATE_PLATEAU);
  CHECK(r.work.distance_evaluations == 16 * (size_t)r.result.iterations);
  CHECK(r.work.point_updates == 4 * (size_t)r.result.iterations);
  CHECK(r.aligned_count == 4);
  CHECK_NEAR(r.aligned[1].x, 2.0, 1e-12);
  datamunge_geometry_IcpRun_free(&r);
  CHECK(r.aligned == NULL);
  datamunge_geometry_IcpRun_free(NULL);

  datamunge_geometry_IcpTrace t;
  CHECK_OK(datamunge_geometry_icp_trace(source, 4, target, 4, 3, 1e-14, NULL, &t));
  CHECK(t.step_count >= 1 && t.point_count == 4);
  CHECK(t.steps[0].before[0].x == 0.1 && t.steps[0].target_indices[1] == 1);
  CHECK(t.steps[0].pose.iterations == 1);
  CHECK(t.run.result.rmse == t.steps[t.step_count - 1].post_nearest_rmse);
  datamunge_geometry_IcpTrace_free(&t);
  CHECK(t.steps == NULL);
  datamunge_geometry_IcpTrace_free(NULL);

  CHECK_OK(datamunge_geometry_icp_run(source, 4, target, 0, 100, 1e-14, NULL, &r));
  CHECK(r.stop == DATAMUNGE_GEOMETRY_ICP_EMPTY_CLOUD && r.aligned_count == 4 && r.aligned[0].x == 0.1);
  datamunge_geometry_IcpRun_free(&r);
  CHECK_OK(datamunge_geometry_icp_run(source, 4, target, 4, 0, 1e-14, NULL, &r));
  CHECK(r.stop == DATAMUNGE_GEOMETRY_ICP_ITERATION_LIMIT && r.result.iterations == 0);
  CHECK(r.work.diagnostic_distance_evaluations == 16);
  datamunge_geometry_IcpRun_free(&r);

  CHECK_STATUS(datamunge_geometry_icp_run(source, 4, target, 4, -1, 1e-14, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ICP budget/tolerance");
  const datamunge_geometry_IcpOptions cap = {7, 0};
  CHECK_STATUS(datamunge_geometry_icp_run(source, 4, target, 4, 1, 1e-14, &cap, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "ICP complete point cap");
  const datamunge_geometry_IcpOptions hist = {0, 20};
  CHECK_STATUS(datamunge_geometry_icp_trace(source, 4, target, 4, 5, 0.0, &hist, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "ICP complete history cap");
  CHECK(t.steps == NULL);
  const datamunge_geometry_Point2D bad[1] = {{NAN, 0}};
  CHECK_STATUS(datamunge_geometry_icp_run(bad, 1, target, 4, 1, 1e-14, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ICP finite points required");
  const datamunge_geometry_Point2D huge[1] = {{1e300, 1e300}};
  CHECK_STATUS(datamunge_geometry_icp_run(huge, 1, target, 4, 1, 1e-14, NULL, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "ICP nonfinite arithmetic");
  return check_finish();
}
