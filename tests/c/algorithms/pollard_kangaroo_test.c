/** @file pollard_kangaroo_test.c
 *  @brief C tests for pollard_kangaroo.h. */
#include "../check.h"
#include <datamunge/algorithms/modular_exponentiation.h>
#include <datamunge/algorithms/pollard_kangaroo.h>

int main(void) {
  const uint64_t P = 1000003, g = 2;
  uint64_t h = 0, pw = 0;
  size_t i, found = 0;
  datamunge_algorithms_KangarooResult r;
  datamunge_algorithms_KangarooRun w;
  datamunge_algorithms_KangarooTrace t;
  datamunge_algorithms_KangarooOptions o = datamunge_algorithms_kangaroo_default_options();
  CHECK(o.max_jumps == 1000000 && o.max_trace_records == 1000000 && o.max_attempts == 8);
  CHECK_OK(datamunge_algorithms_mod_pow(g, 4321, P, &h));
  CHECK_OK(datamunge_algorithms_pollard_kangaroo(g, h, P, 4000, 5000, DATAMUNGE_ALGORITHMS_KANGAROO_DEFAULT_SEED, &r));
  if (r.found) {
    CHECK(r.x >= 4000 && r.x <= 5000);
    CHECK_OK(datamunge_algorithms_mod_pow(g, r.x, P, &pw));
    CHECK(pw == h);
  }
  for (i = 0; i < 20; ++i) {
    CHECK_OK(datamunge_algorithms_pollard_kangaroo(g, h, P, 4000, 5000, i, &r));
    found += r.found;
  }
  CHECK(found > 10);
  /* endpoint shortcut */
  CHECK_OK(datamunge_algorithms_pollard_kangaroo_run(g, h, P, 4321, 9000, 1, o, &w));
  CHECK(w.result.found && w.result.x == 4321 && w.result.jumps == 0 && w.power_calls == 1);
  CHECK_OK(datamunge_algorithms_pollard_kangaroo_run(g, h, P, 10, 9, 1, o, &w));
  CHECK(!w.result.found && w.power_calls == 0);
  CHECK_OK(datamunge_algorithms_pollard_kangaroo_trace(g, h, P, 4000, 5000, 7, o, &t));
  CHECK(t.table_count == 32 * t.run.attempts && t.jump_count == t.run.result.jumps);
  CHECK(t.table[0].step >= 1 && t.table[0].step <= 2 * 31 + 2);
  if (t.jump_count) CHECK(t.jumps[0].distance_after.low == t.jumps[0].step && t.jumps[0].distance_after.high == 0);
  datamunge_algorithms_KangarooTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_pollard_kangaroo(g, h, 1, 0, 10, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "kangaroo modulus must be >=2");
  CHECK_STATUS(datamunge_algorithms_pollard_kangaroo(2, 3, 4, 0, 10, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "kangaroo requires unit base and target");
  o.max_jumps = 10;
  CHECK_STATUS(datamunge_algorithms_pollard_kangaroo_run(g, h, P, 0, 100000, 1, o, &w), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "kangaroo planned tame phase exceeds remaining jump policy");
  o = datamunge_algorithms_kangaroo_default_options();
  o.max_trace_records = 5;
  CHECK_STATUS(datamunge_algorithms_pollard_kangaroo_trace(g, h, P, 0, 100000, 1, o, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "kangaroo history policy");
  return check_finish();
}
