/** @file eclat_test.c
 *  @brief Exercise strided baskets, opaque item ids and actual Eclat trace order. */
#include <datamunge/algorithms/eclat.h>

#include "../check.h"

typedef struct { size_t states, emitted; } Seen;

static datamunge_status state(void* user, const datamunge_algorithms_EclatState* record) {
  Seen* seen = user;
  if (seen->states < 2) {
    CHECK(record->left == SIZE_MAX && record->right == SIZE_MAX && record->steps == 0);
    CHECK(record->items.size == 1 && record->tids.size == 2);
  } else {
    CHECK(record->left == 0 && record->right == 1 && record->items.size == 2);
    CHECK(record->tids.size == 1 && record->tids.data[0] == 0 && record->steps == 2);
  }
  ++seen->states;
  return DATAMUNGE_OK;
}

static datamunge_status emit(void* user, size_t id) {
  Seen* seen = user;
  const size_t order[] = {0, 2, 1};
  CHECK(seen->emitted < 3 && id == order[seen->emitted]);
  ++seen->emitted;
  return DATAMUNGE_OK;
}

int main(void) {
  const size_t mixed[] = {SIZE_MAX, 3, SIZE_MAX};
  const size_t small[] = {3}, large[] = {SIZE_MAX};
  const datamunge_cvec_sz rows[] = {{mixed + 2, 3, -1}, {NULL, 0, 1}, {small, 1, 1}, {large, 1, 1}};
  const datamunge_algorithms_Transactions tx = {rows, 4};
  datamunge_algorithms_VerticalTidsets roots = {0};
  CHECK_OK(datamunge_algorithms_vertical_tidsets(tx, &roots));
  CHECK(roots.count == 2 && roots.items[0].item == 3 && roots.items[1].item == SIZE_MAX);
  CHECK(roots.items[0].tids.data[1] == 2 && roots.items[1].tids.data[1] == 3);
  datamunge_algorithms_VerticalTidsets_free(&roots);

  Seen seen = {0};
  const datamunge_algorithms_EclatObserver observer = {state, emit, &seen};
  const size_t expected_entries = 9 + 4 + 4 + 4 + 3;
  datamunge_algorithms_EclatResult result = {0};
  CHECK_OK(datamunge_algorithms_eclat(tx, 1, expected_entries, &observer, &result));
  CHECK(result.captured_entries == expected_entries && seen.states == 3 && seen.emitted == 3);
  CHECK(result.count == 3 && result.itemsets[2].count == 2 && result.itemsets[2].support == 1);
  CHECK(result.work.incidences == 4 && result.work.intersections == 1 && result.work.peak_frames == 2);
  datamunge_algorithms_EclatResult_free(&result);
  seen = (Seen){0};
  CHECK_STATUS(datamunge_algorithms_eclat(tx, 1, 8, &observer, &result), DATAMUNGE_LENGTH_ERROR);
  CHECK(!seen.states && !seen.emitted);
  CHECK_STR(datamunge_last_error(), "Eclat capture limit exceeded");
  return check_finish();
}
