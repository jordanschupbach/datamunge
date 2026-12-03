/** @file wang_landau_test.c
 *  @brief The C Wang-Landau sampler: binomial density, determinism, records and errors. */
#include <datamunge/algorithms/wang_landau.h>
#include <math.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_WangLandauOptions o = datamunge_algorithms_WangLandauOptions_default();
  o.log_f_min = 1e-4;
  o.max_move_records = 10;
  o.max_check_records = 3;
  datamunge_algorithms_WangLandauWork w;
  CHECK_OK(datamunge_algorithms_wang_landau_work(4, o, &w));
  CHECK(w.complete && w.bins == 5 && w.log_density[0] == 0.0);
  /* g(E) = C(4, E): log 4, log 6, log 4, 0 (loose: a sampled estimate). */
  CHECK_NEAR(w.log_density[2], log(6.0), 0.15);
  CHECK_NEAR(w.log_density[4], 0.0, 0.15);
  CHECK(w.move_record_count == 10 && w.move_records[0].before == 0 && w.move_records[0].proposed == 1);
  CHECK(w.move_records[0].accepted && !w.move_records[0].random_used && w.move_records[0].log_f == 1.0);
  CHECK(w.check_record_count == 3 && w.check_records[0].moves == 5000);
  CHECK(w.check_records[2].histogram[0] + w.check_records[2].histogram[4] > 0);
  CHECK(w.completed_stages >= 14 && w.log_f_remaining <= 1e-4);
  double first = w.log_density[1];
  size_t moves = w.moves;
  datamunge_algorithms_WangLandauWork_free(&w);
  CHECK(w.log_density == NULL);

  /* Same seed, same stream. */
  CHECK_OK(datamunge_algorithms_wang_landau_work(4, o, &w));
  CHECK(w.log_density[1] == first && w.moves == moves);
  datamunge_algorithms_WangLandauWork_free(&w);

  /* Zero move budget: unresolved initial state. */
  o.max_moves = 0;
  CHECK_OK(datamunge_algorithms_wang_landau_work(3, o, &w));
  CHECK(!w.complete && w.moves == 0 && w.log_f_remaining == 1.0);
  datamunge_algorithms_WangLandauWork_free(&w);
  datamunge_algorithms_WangLandauWork_free(NULL);

  o = datamunge_algorithms_WangLandauOptions_default();
  CHECK_STATUS(datamunge_algorithms_wang_landau_work(0, o, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Wang-Landau inputs");
  o.flatness = 1.5;
  CHECK_STATUS(datamunge_algorithms_wang_landau_work(3, o, &w), DATAMUNGE_INVALID_ARGUMENT);
  o = datamunge_algorithms_WangLandauOptions_default();
  o.max_move_records = 100001;
  CHECK_STATUS(datamunge_algorithms_wang_landau_work(3, o, &w), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Wang-Landau budget");
  return check_finish();
}
