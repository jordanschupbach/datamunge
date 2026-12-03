/** @file cheney_test.c
 *  @brief C tests for Cheney evacuation (datamunge/algorithms/cheney.h). */
#include <datamunge/algorithms/cheney.h>

#include <datamunge/base/alloc.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  /* 0 -> 1, 2;  1 -> 3;  2 -> 0;  3 -> (none);  4 unreachable -> 0. Root 0 (twice). */
  const int r0[2] = {1, 2}, r1[1] = {3}, r2[1] = {0}, r4[1] = {0};
  const datamunge_algorithms_ObjectGraphRow rows[5] = {{r0, 2}, {r1, 1}, {r2, 1}, {NULL, 0}, {r4, 1}};
  const int roots[2] = {0, 0};
  const int sizes[4] = {2, 1, 3, 4};
  datamunge_algorithms_ObjectGraph g = {5, rows, 5, roots, 2, sizes, 4};
  datamunge_algorithms_CheneyCopy c;
  CHECK_OK(datamunge_algorithms_cheney_run(&g, false, SIZE_MAX, NULL, NULL, 0, &c));
  CHECK(c.copy_count == 4 && c.to_space_order[0] == 0 && c.to_space_order[1] == 1 && c.to_space_order[2] == 2 &&
        c.to_space_order[3] == 3);
  CHECK(c.forwarding_count == 5 && c.forwarding[4] == -1 && c.forwarding[3] == 3);
  CHECK(c.work.copies == 4 && c.work.root_probes == 2 && c.work.reuses == 2 && c.work.scans == 4);
  CHECK(c.heap_ref_offsets == NULL && c.used_units == 4);
  datamunge_algorithms_CheneyCopy_free(&c);

  datamunge_algorithms_CheneyEvent* ev = NULL;
  size_t nev = 0;
  CHECK_OK(datamunge_algorithms_cheney_run(&g, true, 10, &ev, &nev, 0, &c));
  CHECK(c.heap_num_objects == 4 && c.used_units == 10);
  CHECK(c.offsets[0] == 0 && c.offsets[1] == 2 && c.offsets[2] == 3 && c.offsets[3] == 6);
  CHECK(c.heap_ref_offsets[1] - c.heap_ref_offsets[0] == 2 && c.heap_refs[0] == 1 && c.heap_refs[2] == 3 &&
        c.heap_refs[3] == 0);
  CHECK(c.heap_root_count == 2 && c.heap_roots[1] == 0);
  CHECK(nev == 2 + 4 + 4); /* root probes, field probes, scans */
  CHECK(ev[0].phase == DATAMUNGE_ALGORITHMS_CHENEY_ROOT && ev[0].copied && !ev[1].copied);
  CHECK(ev[nev - 1].phase == DATAMUNGE_ALGORITHMS_CHENEY_SCAN && ev[nev - 1].target == 3);
  datamunge_free(ev);
  datamunge_algorithms_CheneyCopy_free(&c);
  datamunge_algorithms_CheneyCopy_free(NULL);

  CHECK_STATUS(datamunge_algorithms_cheney_run(&g, true, 9, NULL, NULL, 0, &c), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "cheney: survivor size exceeds to-space capacity");
  CHECK_STATUS(datamunge_algorithms_cheney_run(&g, true, 10, &ev, &nev, 3, &c), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "cheney: event budget exhausted");
  CHECK(ev == NULL && nev == 0);
  const int bad_root[1] = {7};
  g.roots = bad_root;
  g.root_count = 1;
  CHECK(datamunge_algorithms_cheney_run(&g, false, SIZE_MAX, NULL, NULL, 0, &c) != DATAMUNGE_OK);
  return check_finish();
}
