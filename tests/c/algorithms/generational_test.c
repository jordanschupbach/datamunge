/** @file generational_test.c
 *  @brief C tests for the generational collector (datamunge/algorithms/generational.h). */
#include <datamunge/algorithms/generational.h>

#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

#include "../check.h"

int main(void) {
  /* Chain fixture: old 0 -> 1 -> 2 -> young 4; young root 3; young garbage 5, 6. */
  datamunge_algorithms_GenerationalInput in;
  CHECK_OK(datamunge_algorithms_generational_chain_example(3, 2, 0, &in));
  CHECK(in.num_objects == 7 && in.roots[0] == 0 && in.roots[1] == 3);
  CHECK(in.refs[2] == 4 && in.ref_offsets[7] == 3 && in.generations[2] == 1 && in.generations[3] == 0);
  datamunge_algorithms_ObjectGraphRow rows[7];
  for (int i = 0; i < 7; ++i) {
    rows[i].ids = in.refs + in.ref_offsets[i];
    rows[i].count = in.ref_offsets[i + 1] - in.ref_offsets[i];
  }
  const datamunge_algorithms_ObjectGraph g = {7, rows, 7, in.roots, 2, NULL, 0};

  datamunge_algorithms_GenerationalRun r;
  CHECK_OK(datamunge_algorithms_minor_gc_run(&g, in.generations, 7, NULL, NULL, 0, &r));
  CHECK(r.promoted[3] && r.promoted[4] && !r.promoted[5] && !r.promoted[0]);
  CHECK(r.young_freed_count == 2 && r.young_freed[0] == 5 && r.young_freed[1] == 6);
  CHECK(r.remembered_count == 1 && r.remembered_set[0] == 2);
  CHECK(r.minor_scanned == 2 && r.full_scanned == 5 && r.full_reachable[4] && !r.full_reachable[6]);
  CHECK(r.work.ages_checked == 7 && r.work.dense_result_slots == 7 && r.work.full_result_slots == 7);
  datamunge_algorithms_GenerationalRun_free(&r);
  datamunge_algorithms_GenerationalRun_free(NULL);

  datamunge_algorithms_GenerationalEvent* ev = NULL;
  size_t nev = 0;
  CHECK_OK(datamunge_algorithms_minor_gc_run(&g, in.generations, 7, &ev, &nev, 0, &r));
  CHECK(nev > 10 && ev[0].kind == DATAMUNGE_ALGORITHMS_GENERATIONAL_ROOT && !ev[0].accepted);
  CHECK(strcmp(datamunge_algorithms_generational_event_label(ev[nev - 1].kind), "full_field") == 0 ||
        strcmp(datamunge_algorithms_generational_event_label(ev[nev - 1].kind), "full_visit") == 0);
  CHECK(strcmp(datamunge_algorithms_generational_event_label((datamunge_algorithms_GenerationalEventKind)99), "") ==
        0);
  datamunge_free(ev);
  datamunge_algorithms_GenerationalRun_free(&r);
  CHECK_STATUS(datamunge_algorithms_minor_gc_run(&g, in.generations, 7, &ev, &nev, 3, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "generational: actual event cap");
  CHECK(ev == NULL);
  CHECK_STATUS(datamunge_algorithms_minor_gc_run(&g, in.generations, 6, NULL, NULL, 0, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "generational: exact generation length required");
  const int bad[7] = {1, 1, 1, 0, 2, 0, 0};
  CHECK_STATUS(datamunge_algorithms_minor_gc_run(&g, bad, 7, NULL, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "generational: ages must be0 or1");

  datamunge_algorithms_GenerationalPrepared p;
  CHECK_OK(datamunge_algorithms_generational_prepare(&g, in.generations, 7, &p));
  CHECK(p.young_count == 4 && p.young_ids[0] == 3 && p.young_index[0] == -1 && p.young_index[4] == 1);
  CHECK(p.slot_count == 1 && p.slot_sources[0] == 2 && p.slot_fields[0] == 0);
  CHECK(p.work.discovery_objects == 7 && p.work.old_fields == 3);
  datamunge_algorithms_YoungCollection c;
  CHECK_OK(datamunge_algorithms_generational_collect(&g, p.young_ids, p.young_count, p.young_index, p.slot_sources,
                                                     p.slot_fields, p.slot_count, &c));
  CHECK(c.survivor_count == 2 && c.survivors[0] == 3 && c.survivors[1] == 4 && c.freed_count == 2);
  CHECK(c.work.remembered_fields == 1 && c.work.seed_candidates == 2);
  datamunge_algorithms_YoungCollection_free(&c);
  CHECK_OK(datamunge_algorithms_generational_collect(&g, p.young_ids, p.young_count, p.young_index, NULL, NULL, 0,
                                                     &c));
  CHECK(c.survivor_count == 1 && c.freed_count == 3);
  datamunge_algorithms_YoungCollection_free(&c);
  datamunge_algorithms_GenerationalPrepared_free(&p);
  datamunge_algorithms_GenerationalInput_free(&in);

  CHECK_STATUS(datamunge_algorithms_generational_chain_example(0, 1, 0, &in), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "generational: old chain must be nonempty");
  CHECK_STATUS(datamunge_algorithms_generational_chain_example(SIZE_MAX, 1, 0, &in), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "generational: dense object id capacity");
  CHECK_STATUS(datamunge_algorithms_generational_chain_example(3, 1, 5, &in), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "generational: complete object quota");
  return check_finish();
}
