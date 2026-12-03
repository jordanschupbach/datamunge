/** @file petrick_test.c
 *  @brief C tests for Petrick's method (petrick.h). */
#include <datamunge/algorithms/petrick.h>

#include "../check.h"

int main(void) {
  /* (0 + 1)(1 + 2): expansion {0,1},{0,2},{1},{1,2}; {1} absorbs {0,1} and {1,2}. */
  const int c0[] = {0, 1}, c1[] = {1, 2};
  const int* chart[] = {c0, c1};
  const size_t sizes[] = {2, 2};
  datamunge_algorithms_PetrickTrace t;
  CHECK_OK(datamunge_algorithms_petrick_trace(chart, sizes, 2, (datamunge_algorithms_PetrickOptions){0, 0}, &t));
  CHECK(t.minimal_covers.count == 1 && t.minimal_covers.offsets[1] == 1 && t.minimal_covers.ids[0] == 1);
  CHECK(t.generated == 6 && t.stage_count == 2);
  CHECK(t.stages[0].generated == 2 && t.stages[0].absorbed == 0 && t.stages[0].term_count == 2);
  CHECK(t.stages[1].generated == 4 && t.stages[1].absorbed == 2 && t.stages[1].term_count == 2);
  /* Stage 2 survivors in size order: {1}, then {0,2}. */
  const size_t b = t.stages[1].term_begin;
  CHECK(t.stage_terms.offsets[b + 1] - t.stage_terms.offsets[b] == 1);
  CHECK(t.stage_terms.ids[t.stage_terms.offsets[b + 1]] == 0 && t.stage_terms.ids[t.stage_terms.offsets[b + 1] + 1] == 2);
  datamunge_algorithms_PetrickTrace_free(&t);
  CHECK(t.stages == NULL);

  /* No clauses: one empty cover. An empty clause: no covers. */
  CHECK_OK(datamunge_algorithms_petrick(NULL, NULL, 0, &t));
  CHECK(t.minimal_covers.count == 1 && t.minimal_covers.offsets[1] == 0);
  datamunge_algorithms_PetrickTrace_free(&t);
  const size_t empty[] = {0};
  CHECK_OK(datamunge_algorithms_petrick(chart, empty, 1, &t));
  CHECK(t.minimal_covers.count == 0);
  datamunge_algorithms_PetrickTrace_free(&t);

  /* Duplicate ids are absorbed: (0 + 0)(0) = {0}. */
  const int d0[] = {0, 0}, d1[] = {0};
  const int* dup[] = {d0, d1};
  const size_t dsizes[] = {2, 1};
  CHECK_OK(datamunge_algorithms_petrick(dup, dsizes, 2, &t));
  CHECK(t.minimal_covers.count == 1 && t.minimal_covers.ids[0] == 0);
  datamunge_algorithms_PetrickTrace_free(&t);

  CHECK_STATUS(datamunge_algorithms_petrick_trace(chart, sizes, 2, (datamunge_algorithms_PetrickOptions){5, 0}, &t),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Petrick work/history policy");
  CHECK(t.stages == NULL);
  const int neg[] = {-1};
  const int* bad[] = {c0, neg};
  const size_t bsizes[] = {0, 1};
  CHECK_STATUS(datamunge_algorithms_petrick(bad, bsizes, 2, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Petrick ids must be nonnegative");
  return check_finish();
}
