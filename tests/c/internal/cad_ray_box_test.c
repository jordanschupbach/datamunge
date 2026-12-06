#include "../../../src/datamunge/cad/detail/ray_box.h"
#include "../check.h"

static void check_box(void) {
  const double                  lo[]        = {-1.0, -1.0, -1.0};
  const double                  hi[]        = {1.0, 1.0, 1.0};
  const double                  flat[]      = {-1.0, 1.0, 1.0};
  const double                  origin[]    = {-2.0, 0.0, 0.0};
  const double                  outside[]   = {-2.0, 1.5, 0.0};
  const double                  direction[] = {1.0, -0.0, 1e-301};
  const datamunge_cad_BoundsRay cache       = datamunge_cad_bounds_ray(direction);
  CHECK(!cache.parallel[0] && cache.parallel[1] && cache.parallel[2]);
  CHECK(cache.inverse[0] == 1.0 && cache.inverse[1] == 0.0 && cache.inverse[2] == 0.0);
  CHECK(datamunge_cad_box_reciprocal(lo, hi, origin, direction, &cache, 1.0, 1.0));
  CHECK(datamunge_cad_box_reciprocal(lo, hi, origin, direction, &cache, 3.0, 3.0));
  CHECK(!datamunge_cad_box_reciprocal(lo, hi, origin, direction, &cache, nextafter(3.0, 4.0), 4.0));
  CHECK(!datamunge_cad_box_reciprocal(lo, hi, outside, direction, &cache, 0.0, 4.0));
  CHECK(datamunge_cad_box_reciprocal(lo, flat, origin, direction, &cache, 1.0, 1.0));
  CHECK(
      !datamunge_cad_box_reciprocal(lo, flat, origin, direction, &cache, nextafter(1.0, 2.0), 4.0));
}

static void check_extremes(void) {
  CHECK(datamunge_cad_ordered_ray_endpoint(-0.0) + 1 == datamunge_cad_ordered_ray_endpoint(0.0));
  double nearby = 1.0;
  for (int i = 0; i < 16; ++i)
    nearby = nextafter(nearby, 2.0);
  CHECK(datamunge_cad_uncertain_ray_endpoints(1.0, nearby));
  CHECK(!datamunge_cad_uncertain_ray_endpoints(1.0, nextafter(nearby, 2.0)));
  CHECK(datamunge_cad_uncertain_ray_endpoints(-nearby, -1.0));
  CHECK(!datamunge_cad_uncertain_ray_endpoints(-nextafter(nearby, 2.0), -1.0));
  double crossing = -0.0;
  for (int i = 0; i < 15; ++i) crossing = nextafter(crossing, -1.0);
  CHECK(datamunge_cad_uncertain_ray_endpoints(crossing, 0.0));
  CHECK(datamunge_cad_uncertain_ray_endpoints(0.0, crossing));
  CHECK(!datamunge_cad_uncertain_ray_endpoints(nextafter(crossing, -1.0), 0.0));

  const double                  lo[]        = {-1e308, -1.0, -1.0};
  const double                  hi[]        = {1e308, 1.0, 1.0};
  const double                  direction[] = {-1.0, 0.0, 0.0};
  const double                  origin[]    = {1e308, 0.0, 0.0};
  const datamunge_cad_BoundsRay cache       = datamunge_cad_bounds_ray(direction);
  CHECK(datamunge_cad_box_division(lo, hi, origin, direction, 0.0, 1e300));
  CHECK(datamunge_cad_box_reciprocal(lo, hi, origin, direction, &cache, 0.0, 1e300));
  CHECK(!datamunge_cad_box_reciprocal(lo, hi, origin, direction, &cache, -2.0, -1.0));
}

int main(void) {
  check_box();
  check_extremes();
  return check_finish();
}
