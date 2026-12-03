/** @file vincenty_test.c
 *  @brief The C Vincenty inverse and haversine: reference distances, special cases and errors. */
#include <datamunge/algorithms/vincenty.h>
#include <math.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_VincentyResult r;
  /* One degree of longitude on the equator: a * pi / 180. */
  CHECK_OK(datamunge_algorithms_vincenty_inverse(0, 0, 0, 1, 200, 1e-12, &r));
  CHECK(r.converged);
  CHECK_NEAR(r.distance_m, 6378137.0 * 3.14159265358979323846 / 180.0, 1e-6);
  /* Flinders Peak to Buninyong (Vincenty 1975): 54972.271 m. */
  CHECK_OK(datamunge_algorithms_vincenty_inverse(-(37 + 57 / 60.0 + 3.72030 / 3600), 144 + 25 / 60.0 + 29.52440 / 3600,
                                                 -(37 + 39 / 60.0 + 10.15610 / 3600), 143 + 55 / 60.0 + 35.38390 / 3600,
                                                 200, 1e-12, &r));
  CHECK(r.converged && r.iterations > 0);
  CHECK_NEAR(r.distance_m, 54972.271, 1e-3);
  /* Coincident points, including the pole with different longitudes. */
  CHECK_OK(datamunge_algorithms_vincenty_inverse(90, 10, 90, -170, 200, 1e-12, &r));
  CHECK(r.converged && r.distance_m == 0.0 && r.iterations == 0);
  CHECK_OK(datamunge_algorithms_vincenty_inverse(10, -180, 10, 180, 200, 1e-12, &r));
  CHECK(r.converged && r.distance_m == 0.0);
  /* Near-antipodal points do not converge in one iteration. */
  CHECK_OK(datamunge_algorithms_vincenty_inverse(0, 0, 0.5, 179.7, 1, 1e-12, &r));
  CHECK(!r.converged && isnan(r.distance_m) && r.iterations == 1);

  datamunge_algorithms_VincentyWork w;
  CHECK_OK(datamunge_algorithms_vincenty_work(0, 0, 10, 10, 200, 1e-12, 2, &w));
  CHECK(w.result.converged && w.step_count == 2 && w.steps[0].before == 10 * 3.14159265358979323846 / 180.0);
  CHECK(w.steps[1].delta == fabs(w.steps[1].after - w.steps[1].before));
  datamunge_algorithms_VincentyWork_free(&w);
  CHECK(w.steps == NULL);
  datamunge_algorithms_VincentyWork_free(NULL);

  CHECK_STATUS(datamunge_algorithms_vincenty_work(NAN, 0, 0, 0, 200, 1e-12, 0, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Vincenty finite inputs");
  CHECK_STATUS(datamunge_algorithms_vincenty_work(91, 0, 0, 0, 200, 1e-12, 0, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Vincenty input range");
  CHECK_STATUS(datamunge_algorithms_vincenty_work(0, 0, 0, 1, 200, 1e-12, 1000001, &w), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Vincenty history cap");

  double d = 0;
  CHECK_OK(datamunge_algorithms_haversine_distance(0, 0, 0, 180, 1.0, &d));
  CHECK_NEAR(d, 3.14159265358979323846, 1e-15);
  CHECK_OK(datamunge_algorithms_haversine_distance(0, 0, 0, 1, 6371000.0, &d));
  CHECK_NEAR(d, 6371000.0 * 3.14159265358979323846 / 180.0, 1e-6);
  CHECK_STATUS(datamunge_algorithms_haversine_distance(0, 0, 0, 0, 0, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "haversine range");
  CHECK_STATUS(datamunge_algorithms_haversine_distance(INFINITY, 0, 0, 0, 1, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "haversine finite input");
  return check_finish();
}
