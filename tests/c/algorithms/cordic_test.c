/** @file cordic_test.c
 *  @brief C tests for datamunge/algorithms/cordic.h.
 */
#include "../check.h"

#include <datamunge/algorithms/cordic.h>
#include <datamunge/base/alloc.h>

#include <stdlib.h>

int main(void) {
  datamunge_algorithms_SinCos sc;
  CHECK_OK(datamunge_algorithms_cordic_sincos(0.0, 0, &sc));
  CHECK(sc.sin == 0.0 && sc.cos == 1.0);
  CHECK_OK(datamunge_algorithms_cordic_sincos(0.5, 40, &sc));
  CHECK_NEAR(sc.sin, sin(0.5), 1e-11);
  CHECK_NEAR(sc.cos, cos(0.5), 1e-11);
  CHECK_OK(datamunge_algorithms_cordic_sincos(3.0, 60, &sc)); /* folded branch */
  CHECK_NEAR(sc.sin, sin(3.0), 1e-14);
  CHECK_NEAR(sc.cos, cos(3.0), 1e-14);
  CHECK_STATUS(datamunge_algorithms_cordic_sincos(INFINITY, 40, &sc), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CORDIC: angle must be finite");
  CHECK_STATUS(datamunge_algorithms_cordic_sincos(1.0, 1076, &sc), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CORDIC: iterations must be in [0,1075]");
  CHECK_STATUS(datamunge_algorithms_cordic_sincos(1.0, -1, &sc), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_algorithms_CordicReduction red;
  CHECK_OK(datamunge_algorithms_cordic_reduce(3.0, &red));
  CHECK(red.flipped && red.principal == 3.0 && red.reduced == 3.0 - 3.14159265358979323846);
  CHECK_OK(datamunge_algorithms_cordic_reduce(-0.25, &red));
  CHECK(!red.flipped && red.reduced == -0.25);
  CHECK_STATUS(datamunge_algorithms_cordic_reduce(NAN, &red), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_algorithms_CordicConstant* k =
      (datamunge_algorithms_CordicConstant*)malloc(DATAMUNGE_ALGORITHMS_CORDIC_ROTATION_LIMIT * sizeof *k);
  CHECK_OK(datamunge_algorithms_cordic_stage_constants(DATAMUNGE_ALGORITHMS_CORDIC_ROTATION_LIMIT, k));
  CHECK(k[0].index == 0 && k[0].shift == 1.0 && k[0].angle == atan(1.0));
  CHECK(k[1].shift == 0.5 && k[1074].shift == ldexp(1.0, -1074) && k[1074].index == 1074);
  CHECK(k[1074].shift > 0.0);
  free(k);
  CHECK_OK(datamunge_algorithms_cordic_stage_constants(0, NULL));

  datamunge_algorithms_CordicAnalysis a;
  CHECK_OK(datamunge_algorithms_cordic_sincos_analyze(0.7, 30, &a));
  CHECK(a.iterations == 30 && a.work.rotations == 30 && a.work.final_products == 2 && a.work.normalizations == 0);
  CHECK(a.result.sin == a.raw_y * a.inverse_gain);
  CHECK(fabs(a.residual) < 1e-8);

  datamunge_algorithms_CordicTrace t;
  CHECK_OK(datamunge_algorithms_cordic_sincos_trace(0.7, 30, 1075, &t));
  CHECK(t.step_count == 30 && t.analysis.work.normalizations == 30);
  CHECK(t.steps[0].x_before == 1.0 && t.steps[0].y_before == 0.0 && t.steps[0].direction == 1);
  CHECK(t.steps[29].x == t.analysis.raw_x && t.steps[29].z == t.analysis.residual);
  CHECK(t.analysis.result.sin == a.result.sin);
  datamunge_algorithms_CordicTrace_free(&t);
  CHECK(t.steps == NULL);
  CHECK_STATUS(datamunge_algorithms_cordic_sincos_trace(0.7, 30, 10, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "CORDIC: complete trace cap");
  CHECK_OK(datamunge_algorithms_cordic_sincos_trace(0.7, 0, 0, &t));
  CHECK(t.step_count == 0 && t.steps == NULL && t.analysis.result.cos == 1.0);
  datamunge_algorithms_CordicTrace_free(&t);

  const double angles[3] = {0.1, -1.0, 2.5};
  const int counts[2] = {10, 50};
  datamunge_algorithms_CordicErrorRow rows[2];
  CHECK_OK(datamunge_algorithms_cordic_error_sweep(angles, 3, counts, 2, 100000, rows));
  CHECK(rows[0].iterations == 10 && rows[0].samples == 3 && rows[0].has_samples);
  CHECK(rows[1].max_component_error < rows[0].max_component_error);
  CHECK(rows[1].max_component_error < 1e-14);
  CHECK(rows[0].max_component_error == (rows[0].max_sin_error < rows[0].max_cos_error ? rows[0].max_cos_error
                                                                                        : rows[0].max_sin_error));
  CHECK_STATUS(datamunge_algorithms_cordic_error_sweep(angles, 3, counts, 2, 5, rows), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "CORDIC sweep: complete evaluation cap");
  CHECK_OK(datamunge_algorithms_cordic_error_sweep(NULL, 0, counts, 2, 0, rows));
  CHECK(!rows[0].has_samples && rows[0].samples == 0 && rows[0].max_sin_error == 0.0);
  return check_finish();
}
