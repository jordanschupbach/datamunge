/* C tests for datamunge/algorithms/arc_consistency.h. */
#include <datamunge/algorithms/arc_consistency.h>

#include "../check.h"

/* x_i < x_j for i < j. */
static datamunge_status ordered(int i, int a, int j, int b, void* user, bool* out) {
  (void)user;
  *out = i < j ? a < b : a > b;
  return DATAMUNGE_OK;
}

static datamunge_status not_equal(int i, int a, int j, int b, void* user, bool* out) {
  (void)i;
  (void)j;
  ++*(int*)user;
  *out = a != b;
  return DATAMUNGE_OK;
}

static datamunge_status fails(int i, int a, int j, int b, void* user, bool* out) {
  (void)i, (void)a, (void)j, (void)b, (void)user, (void)out;
  return datamunge_error(DATAMUNGE_LOGIC_ERROR, "boom");
}

int main(void) {
  /* x0 < x1 < x2 over 1..5: x0 -> {1,2,3}, x1 -> {2,3,4}, x2 -> {3,4,5}. */
  const int values[] = {1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5};
  const size_t offsets[] = {0, 5, 10, 15};
  const datamunge_algorithms_Ac3Arc arcs[] = {{0, 1}, {1, 0}, {1, 2}, {2, 1}};
  datamunge_algorithms_Ac3Result r;
  CHECK_OK(datamunge_algorithms_ac3(values, offsets, 3, arcs, 4, ordered, NULL, &r));
  CHECK(r.consistent);
  CHECK(r.variable_count == 3);
  CHECK(r.offsets[1] == 3 && r.offsets[2] == 6 && r.offsets[3] == 9);
  CHECK(r.values[0] == 1 && r.values[2] == 3);
  CHECK(r.values[3] == 2 && r.values[5] == 4);
  CHECK(r.values[6] == 3 && r.values[8] == 5);
  CHECK(r.removals == 6);
  CHECK(r.candidates[0] == 15 && r.candidates[r.candidate_count - 1] == 9);
  CHECK(r.revisions >= 4 && r.checks > 0);
  datamunge_algorithms_Ac3Result_free(&r);
  CHECK(r.values == NULL);

  /* Two variables, both {1}, must differ: inconsistent. */
  const int one[] = {1, 1};
  const size_t off2[] = {0, 1, 2};
  const datamunge_algorithms_Ac3Arc pair[] = {{0, 1}, {1, 0}};
  int calls = 0;
  CHECK_OK(datamunge_algorithms_ac3(one, off2, 2, pair, 2, not_equal, &calls, &r));
  CHECK(!r.consistent);
  CHECK(calls == 1 && r.checks == 1 && r.removals == 1);
  datamunge_algorithms_Ac3Result_free(&r);

  /* Empty problem and errors. */
  CHECK_OK(datamunge_algorithms_ac3(NULL, NULL, 0, NULL, 0, ordered, NULL, &r));
  CHECK(r.consistent && r.candidate_count == 1 && r.candidates[0] == 0);
  datamunge_algorithms_Ac3Result_free(&r);
  const datamunge_algorithms_Ac3Arc bad[] = {{0, 3}};
  CHECK_STATUS(datamunge_algorithms_ac3(values, offsets, 3, bad, 1, ordered, NULL, &r), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "ac3: arc variable out of range");
  CHECK_STATUS(datamunge_algorithms_ac3(values, offsets, 3, arcs, 4, fails, NULL, &r), DATAMUNGE_LOGIC_ERROR);
  CHECK(r.values == NULL);
  return check_finish();
}
