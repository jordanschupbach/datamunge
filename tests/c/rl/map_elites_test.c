/** @file map_elites_test.c
 *  @brief Check native MAP-Elites cell ordering, tie policy and parameter ownership. */
#include <datamunge/rl/map_elites.h>
#include <float.h>
#include <math.h>

#include "../check.h"

int main(void) {
  const size_t            bins[]    = {2, 3};
  const double            widths[]  = {.25, .5};
  const double            point[]   = {.25, .5};
  const double            extreme[] = {DBL_MAX, DBL_MAX};
  datamunge_rl_MapElites* archive   = NULL;
  datamunge_rl_MapElites* clone     = NULL;
  CHECK_OK(datamunge_rl_MapElites_create(bins, widths, &archive));
  size_t exhausted_cell = 12;
  CHECK_STATUS(datamunge_rl_map_elites_cell(bins, widths, SIZE_MAX, point, 0, &exhausted_cell),
               DATAMUNGE_OVERFLOW);
  CHECK(exhausted_cell == 12);

  datamunge_rl_MapElitesElite entry;
  CHECK_OK(datamunge_rl_MapElites_get(archive, 4, &entry));
  CHECK(!entry.occupied && !entry.parameters.data);
  CHECK_STATUS(datamunge_rl_MapElites_get(archive, 6, &entry), DATAMUNGE_OUT_OF_RANGE);

  double                   values[] = {2, 6, 8};
  const datamunge_cvec_f64 reversed = {values + 2, 2, -2};
  const datamunge_cvec_f64 empty    = datamunge_cvec_f64_of(NULL, 0);
  size_t                   cell;
  bool                     replaced;
  CHECK_OK(datamunge_rl_MapElites_insert(archive, point, -3, reversed, &cell, &replaced));
  CHECK(cell == 4 && replaced);
  values[0] = -100;
  CHECK_OK(datamunge_rl_MapElites_get(archive, cell, &entry));
  CHECK(entry.occupied && entry.id == 0 && entry.score == -3 && entry.parameters.size == 2);
  CHECK(
      datamunge_cvec_f64_get(entry.parameters, 0) == 8 &&
      datamunge_cvec_f64_get(entry.parameters, 1) == 2);
  CHECK_OK(datamunge_rl_MapElites_insert(archive, point, -3, empty, &cell, &replaced));
  CHECK(cell == 4 && !replaced);
  CHECK_OK(datamunge_rl_MapElites_copy(archive, &clone));

  const double invalid[] = {-1, 0};
  CHECK_STATUS(
      datamunge_rl_MapElites_insert(archive, invalid, 0, empty, &cell, &replaced),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MapElites: invalid descriptor or score");
  const datamunge_cvec_f64 oversized = {values, PTRDIFF_MAX / sizeof(double) + 1, 1};
  CHECK_STATUS(
      datamunge_rl_MapElites_insert(archive, point, 0, oversized, &cell, &replaced),
      DATAMUNGE_NO_MEMORY);
  CHECK_OK(datamunge_rl_MapElites_get(archive, 4, &entry));
  CHECK(entry.id == 0 && entry.score == -3);

  /* A caller can insert a better score using a view into the old elite's parameters. */
  CHECK_OK(datamunge_rl_MapElites_insert(archive, point, 1, entry.parameters, &cell, &replaced));
  CHECK(cell == 4 && replaced);
  CHECK_OK(datamunge_rl_MapElites_get(archive, cell, &entry));
  CHECK(entry.id == 2 && entry.score == 1 && datamunge_cvec_f64_get(entry.parameters, 1) == 2);
  CHECK_OK(datamunge_rl_MapElites_get(clone, cell, &entry));
  CHECK(entry.id == 0 && entry.score == -3 && datamunge_cvec_f64_get(entry.parameters, 1) == 2);

  CHECK_OK(datamunge_rl_MapElites_insert(clone, extreme, 0, empty, &cell, &replaced));
  CHECK(cell == 5 && replaced);
  CHECK_OK(datamunge_rl_MapElites_get(clone, cell, &entry));
  CHECK(entry.id == 2 && entry.occupied && entry.parameters.size == 0);
  datamunge_rl_MapElites_free(clone);
  datamunge_rl_MapElites_free(archive);
  datamunge_rl_MapElites_free(NULL);
  return check_finish();
}
