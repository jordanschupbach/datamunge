/** @file halving_search_test.c
 *  @brief C search callbacks, ordering and propagation of callback failures. */
#include <datamunge/nn/halving_search.h>
#include <stdbool.h>
#include "../check.h"

typedef struct Trace {
  int started, advanced, duration_calls;
  int ids[48], resources[48], brackets[48];
  double times[48];
  bool fail, infinite_duration;
} Trace;

static datamunge_status start(void* user, int position, int* id) {
  Trace* t = user;
  CHECK(position == t->started++);
  *id = 9 - position;
  return DATAMUNGE_OK;
}

static datamunge_status advance(void* user, int id, int resource, int bracket, double time, double* loss) {
  Trace* t = user;
  const int i = t->advanced++;
  t->ids[i] = id;
  t->resources[i] = resource;
  t->brackets[i] = bracket;
  t->times[i] = time;
  *loss = 1.0;
  return t->fail ? datamunge_error(DATAMUNGE_RUNTIME_ERROR, "advance failed") : DATAMUNGE_OK;
}

static datamunge_status duration(void* user, int id, int additional, double* elapsed) {
  (void)id;
  Trace* t = user;
  ++t->duration_calls;
  *elapsed = t->infinite_duration ? INFINITY : additional;
  return DATAMUNGE_OK;
}

int main(void) {
  Trace sync = {0};
  CHECK_OK(datamunge_nn_hyperband_search(start, advance, &sync));
  CHECK(sync.started == 10 && sync.advanced == 14);
  CHECK(sync.ids[0] == 9 && sync.ids[3] == 6 && sync.ids[4] == 6 && sync.ids[5] == 7 && sync.ids[6] == 6);
  CHECK(sync.resources[0] == 1 && sync.resources[4] == 2 && sync.resources[6] == 4 && sync.brackets[6] == 2);
  CHECK(sync.brackets[7] == 1 && sync.brackets[13] == 0 && sync.times[0] == -1);

  Trace asha = {0};
  CHECK_OK(datamunge_nn_asha_search(8, start, advance, duration, &asha));
  CHECK(asha.started == 8 && asha.advanced > 8 && asha.advanced == asha.duration_calls);
  CHECK(asha.ids[0] == 9 && asha.ids[1] == 8 && asha.times[0] == 1 && asha.times[1] == 1);
  for (int i = 1; i < asha.advanced; ++i)
    CHECK(asha.times[i] >= asha.times[i - 1] && asha.brackets[i] == 0);

  Trace failed = {.fail = true};
  CHECK_STATUS(datamunge_nn_asha_search(8, start, advance, duration, &failed), DATAMUNGE_RUNTIME_ERROR);
  CHECK(failed.started == 2 && failed.advanced == 1);
  Trace invalid = {.infinite_duration = true};
  CHECK_STATUS(datamunge_nn_asha_search(8, start, advance, duration, &invalid), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(invalid.started == 1 && invalid.advanced == 0);
  CHECK_STATUS(datamunge_nn_asha_search(-1, start, advance, duration, &invalid), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
