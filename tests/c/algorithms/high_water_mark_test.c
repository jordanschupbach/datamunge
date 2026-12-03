/* C tests for datamunge/algorithms/high_water_mark.h */
#include "../check.h"
#include <datamunge/algorithms/high_water_mark.h>

int main(void) {
  /* path 0-1-2-3 plus detour 0-4-3; h: 0,5,1,0,3 */
  const size_t edges[] = {0, 1, 1, 2, 2, 3, 0, 4, 4, 3};
  const double h[] = {0.0, 5.0, 1.0, 0.0, 3.0};
  datamunge_algorithms_HighWaterMark r;
  CHECK_OK(datamunge_algorithms_high_water_mark(5, edges, 5, 0, 3, h, 5, 0, &r));
  CHECK(r.level == 3.0);
  CHECK(r.below == 1);   /* only s */
  CHECK(r.at_most == 4); /* 0, 4, 3, 2 */
  CHECK_OK(datamunge_algorithms_high_water_mark(5, edges, 5, 0, 3, h, 5, 1, &r));
  CHECK(r.level == 3.0);
  CHECK(r.at_most == 3); /* 0, 4, 3 (directed: 3 -> nothing) */
  /* unreachable goal */
  CHECK_OK(datamunge_algorithms_high_water_mark(5, edges, 5, 3, 0, h, 5, 1, &r));
  CHECK(isinf(r.level) && r.below == 0 && r.at_most == 0);
  CHECK_STATUS(datamunge_algorithms_high_water_mark(5, edges, 5, 5, 0, h, 5, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "high_water_mark: vertex out of range");
  CHECK_STATUS(datamunge_algorithms_high_water_mark(5, edges, 5, 0, 1, h, 4, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "high_water_mark: one heuristic value per vertex");
  CHECK_STATUS(datamunge_algorithms_high_water_mark(4, edges, 5, 0, 1, h, 4, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "high_water_mark: edge vertex out of range");
  /* start == goal */
  CHECK_OK(datamunge_algorithms_high_water_mark(5, edges, 5, 1, 1, h, 5, 0, &r));
  CHECK(r.level == 5.0 && r.below == 0 && r.at_most == 5);
  return check_finish();
}
