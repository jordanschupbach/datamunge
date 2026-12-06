/** @file exchange_sorts_test.c
 *  @brief Check pancake reversal and search events with a bounded trace. */
#include <datamunge/algorithms/exchange_sorts.h>

#include "../check.h"

typedef struct {
  size_t flips;
  size_t steps;
} History;

static datamunge_status observe_flip(void* userdata, size_t prefix, const int* values, size_t count) {
  History* history = userdata;
  CHECK(count == 3 && prefix == 3);
  CHECK(values[0] == 2 && values[1] == 1 && values[2] == 3);
  ++history->flips;
  return DATAMUNGE_OK;
}

static datamunge_status observe_step(void* userdata, size_t prefix, size_t maximum, size_t begin, size_t end,
                                     const int* values, size_t count) {
  History* history = userdata;
  CHECK(count == 3 && maximum == 0);
  CHECK(prefix == 3 - history->steps);
  CHECK(begin == history->steps && end == history->steps + 1);
  CHECK(values[2] == 3);
  ++history->steps;
  return DATAMUNGE_OK;
}

int main(void) {
  int values[] = {3, 1, 2};
  History history = {0};
  CHECK_OK(datamunge_algorithms_pancake_sort_trace(values, 3, 17, NULL, observe_step, &history));
  CHECK(history.steps == 2 && values[0] == 1 && values[1] == 2 && values[2] == 3);

  int reverse[] = {3, 1, 2};
  CHECK_STATUS(datamunge_algorithms_pancake_sort_trace(reverse, 3, 9, observe_flip, observe_step, &history),
               DATAMUNGE_LENGTH_ERROR);
  CHECK(history.flips == 1);
  CHECK_STR(datamunge_last_error(), "pancake history cap");
  CHECK_OK(datamunge_algorithms_pancake_sort(reverse, 3, NULL, NULL));
  CHECK(reverse[0] == 1 && reverse[1] == 2 && reverse[2] == 3);
  CHECK_OK(datamunge_algorithms_pancake_sort_trace(NULL, 0, 0, NULL, NULL, NULL));
  return check_finish();
}
