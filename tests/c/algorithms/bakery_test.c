/* C tests for datamunge/algorithms/bakery.h. */
#include <datamunge/algorithms/bakery.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_BakeryTicket t[] = {{2, 1}, {0, 0}, {1, 3}, {2, 0}};
  size_t order[4], k = 0;
  CHECK_OK(datamunge_algorithms_bakery_service_order(t, 4, order, &k));
  CHECK(k == 3 && order[0] == 3 && order[1] == 0 && order[2] == 1);
  CHECK(datamunge_algorithms_bakery_next(t, 4) == 3);
  CHECK(datamunge_algorithms_bakery_next(t + 1, 1) == SIZE_MAX);
  bool ok = false;
  CHECK_OK(datamunge_algorithms_bakery_mutual_exclusion_holds(t, 4, &ok));
  CHECK(ok);
  const datamunge_algorithms_BakeryTicket dup[] = {{2, 1}, {2, 1}};
  CHECK_OK(datamunge_algorithms_bakery_mutual_exclusion_holds(dup, 2, &ok));
  CHECK(!ok);

  datamunge_algorithms_BakeryLock* lock = NULL;
  CHECK_OK(datamunge_algorithms_BakeryLock_create(2, &lock));
  CHECK(datamunge_algorithms_BakeryLock_size(lock) == 2);
  CHECK_OK(datamunge_algorithms_BakeryLock_lock(lock, 0));
  CHECK(datamunge_algorithms_BakeryLock_max_ticket(lock) == 1);
  CHECK_OK(datamunge_algorithms_BakeryLock_unlock(lock, 0));
  CHECK_STATUS(datamunge_algorithms_BakeryLock_lock(lock, 2), DATAMUNGE_OUT_OF_RANGE);
  datamunge_algorithms_BakeryLock_free(lock);
  CHECK_STATUS(datamunge_algorithms_BakeryLock_create(0, &lock), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BakeryLock: need at least one thread");

  /* With choosing flags the protocol is safe; without them two processes can collide. */
  datamunge_algorithms_BakeryModelOptions o = {2, true, 6};
  datamunge_algorithms_BakeryCheck c;
  CHECK_OK(datamunge_algorithms_bakery_model_check(&o, &c));
  CHECK(c.mutual_exclusion && c.max_critical == 1 && c.counterexample == NULL && c.states > 10);
  datamunge_algorithms_BakeryCheck_free(&c);
  o.use_choosing = false;
  CHECK_OK(datamunge_algorithms_bakery_model_check(&o, &c));
  CHECK(!c.mutual_exclusion && c.max_critical == 2 && c.counterexample_size > 0);
  CHECK_CONTAINS(c.counterexample[c.counterexample_size - 1].action, "enter critical section");
  datamunge_algorithms_BakeryCheck_free(&c);
  o.processes = 5;
  CHECK_STATUS(datamunge_algorithms_bakery_model_check(&o, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bakery_model_check: processes must be 1 to 4");

  datamunge_algorithms_BakeryModelOptions so = {3, true, 6};
  datamunge_algorithms_BakerySimulation s;
  CHECK_OK(datamunge_algorithms_bakery_simulate(&so, 500, 1, &s));
  CHECK(s.steps == 500 && s.processes == 3 && s.violations == 0);
  CHECK(s.entries[0] + s.entries[1] + s.entries[2] == s.order_size && s.order_size > 0);
  CHECK(s.phase[0] == DATAMUNGE_ALGORITHMS_BAKERY_DOORWAY || s.phase[1] == DATAMUNGE_ALGORITHMS_BAKERY_DOORWAY ||
        s.phase[2] == DATAMUNGE_ALGORITHMS_BAKERY_DOORWAY);
  datamunge_algorithms_BakerySimulation_free(&s);
  so.processes = 0;
  CHECK_STATUS(datamunge_algorithms_bakery_simulate(&so, 5, 1, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bakery_simulate: processes must be 1 to 64");
  return check_finish();
}
