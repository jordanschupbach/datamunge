/** @file d_optimal_test.c
 *  @brief The C D-optimal design search and design criteria: a 2^2 factorial, rank checks, errors. */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/d_optimal.h>
#include <math.h>

#include "../check.h"

int main(void) {
  /* Candidates: intercept + two factors on {-1, 0, 1}^2 (9 points). */
  double cand[27];
  for (int i = 0; i < 9; ++i) {
    cand[3 * i] = 1;
    cand[3 * i + 1] = (double)(i / 3 - 1);
    cand[3 * i + 2] = (double)(i % 3 - 1);
  }
  datamunge_cmat_f64 cv = {cand, 9, 3, 3, 1};
  /* The 2^2 factorial (corners) has M = 4 I: log|M| = 3 log 4, D = 4^(1)/4 = 1, A = 1. */
  const double corners[] = {1, -1, -1, 1, -1, 1, 1, 1, -1, 1, 1, 1};
  datamunge_cmat_f64 dv = {corners, 4, 3, 3, 1};
  datamunge_stats_DesignCriteria c;
  CHECK_OK(datamunge_stats_design_criteria(dv, cv, &c));
  CHECK(c.runs == 4 && c.parameters == 3 && c.rank == 3 && c.estimable);
  CHECK_NEAR(c.log_det, 3 * log(4.0), 1e-12);
  CHECK_NEAR(c.d_criterion, 1, 1e-12);
  CHECK_NEAR(c.a_criterion, 1, 1e-12);
  CHECK_NEAR(c.g_efficiency, 1, 1e-12); /* max f'M^-1 f = 3/4 at the corners */

  datamunge_stats_DOptimalOptions o = datamunge_stats_d_optimal_defaults();
  CHECK(o.starts == 20 && o.seed == 1 && !o.allow_repeats);
  size_t* rows = NULL;
  size_t ex = 0;
  CHECK_OK(datamunge_stats_d_optimal_design(cv, 4, &o, &rows, &c, &ex));
  CHECK(rows[0] == 0 && rows[1] == 2 && rows[2] == 6 && rows[3] == 8); /* the four corners */
  CHECK_NEAR(c.log_det, 3 * log(4.0), 1e-9);
  datamunge_free(rows);

  const double singular[] = {1, 0, 1, 0};
  datamunge_cmat_f64 sv = {singular, 2, 2, 2, 1};
  CHECK_OK(datamunge_stats_design_criteria(sv, sv, &c));
  CHECK(!c.estimable && c.rank == 1 && isinf(c.a_criterion) && c.d_criterion == 0);
  CHECK_STATUS(datamunge_stats_d_optimal_design(sv, 2, &o, &rows, &c, &ex), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "d_optimal_design: candidate set cannot estimate every parameter");
  CHECK_STATUS(datamunge_stats_d_optimal_design(cv, 2, &o, &rows, &c, &ex), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_d_optimal_design(cv, 10, &o, &rows, &c, &ex), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "d_optimal_design: more runs than candidates without repeats");
  datamunge_cmat_f64 empty = {cand, 0, 3, 3, 1};
  CHECK_STATUS(datamunge_stats_design_criteria(empty, cv, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "d-optimal design: empty design");
  return check_finish();
}
