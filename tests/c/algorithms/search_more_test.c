#include <datamunge/algorithms/search_more.h>
#include <limits.h>

#include "../check.h"

int main(void) {
  const uint8_t                   turn[] = {1, 0, 1, 0, 0, 0, 1, 1, 1};
  datamunge_algorithms_DStarRoute route  = {0};
  CHECK_OK(datamunge_algorithms_jump_point_search(turn, 3, 3, 1, 0, 0, 1, &route));
  CHECK(route.found && route.length == 3 && route.cost == 2);
  const int expected[] = {1, 0, 1, 1, 0, 1};
  CHECK(memcmp(route.cells, expected, sizeof expected) == 0);
  datamunge_algorithms_DStarRoute_free(&route);

  const uint8_t corridor[10] = {0};
  CHECK_OK(datamunge_algorithms_jump_point_search(corridor, 1, 10, 0, 8, 0, 0, &route));
  CHECK(route.found && route.length == 9 && route.cost == 8);
  for (size_t i = 0; i < route.length; ++i)
    CHECK(route.cells[2 * i] == 0 && route.cells[2 * i + 1] == 8 - (int)i);
  datamunge_algorithms_DStarRoute_free(&route);
  CHECK_OK(datamunge_algorithms_jump_point_search(corridor, 1, 10, 0, 9, 0, 9, &route));
  CHECK(route.found && route.length == 1 && route.cost == 0 && route.cells[1] == 9);
  datamunge_algorithms_DStarRoute_free(&route);

  CHECK_OK(datamunge_algorithms_jump_point_search(turn, 3, 3, 1, 0, 2, 0, &route));
  CHECK(!route.found && !route.cells && route.length == 0 && route.cost == 0);
  const uint8_t split[] = {0, 1, 0};
  CHECK_OK(datamunge_algorithms_jump_point_search(split, 1, 3, 0, 0, 0, 2, &route));
  CHECK(!route.found && !route.cells);
  CHECK_OK(datamunge_algorithms_jump_point_search(split, 1, 3, -1, 0, 0, 2, &route));
  CHECK(!route.found && !route.cells);
  CHECK_STATUS(
      datamunge_algorithms_jump_point_search(NULL, 1, 1, 0, 0, 0, 0, &route),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_algorithms_jump_point_search(NULL, 0, 1, 0, 0, 0, 0, &route),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_algorithms_jump_point_search(turn, 2, INT_MAX, 0, 0, 0, 0, &route),
      DATAMUNGE_LENGTH_ERROR);
  return check_finish();
}
