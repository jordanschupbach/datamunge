/** @file optim_boxed_search_detail_test.c
 *  @brief C tests for the private src/datamunge/optim/boxed_search_detail.h. */
#include "../../../src/datamunge/optim/boxed_search_detail.h"
#include "../check.h"

static datamunge_status identity(void* self, const double* x, size_t n, double* value) {
  (void)self;
  *value = n ? x[0] : 0.0;
  return DATAMUNGE_OK;
}

int main(void) {
  const double                      lower[2] = {-1.0, 2.0}, upper[2] = {1.0, 2.0};
  const double                      bad[2]     = {-1.0, HUGE_VAL};
  const double                      wide_lo[1] = {-1e308}, wide_hi[1] = {1e308};
  double                            start[2] = {0.5, 7.0}, unit[2] = {0.0, 0.0}, value = 0.0;
  datamunge_optim_ArbitraryFunction f = {NULL, identity};

  CHECK_OK(datamunge_optim_detail_validate_box(2, lower, 2, upper, 2, 1));
  CHECK_STATUS(
      datamunge_optim_detail_validate_box(2, lower, 2, upper, 2, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Boxed search requires a nonempty box and positive budget");
  CHECK_STATUS(
      datamunge_optim_detail_validate_box(0, lower, 0, upper, 0, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_optim_detail_validate_box(2, lower, 1, upper, 2, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_optim_detail_validate_box(2, lower, 2, bad, 2, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Boxed search requires finite ordered bounds");
  CHECK_STATUS(
      datamunge_optim_detail_validate_box(2, upper, 2, lower, 2, 1), DATAMUNGE_INVALID_ARGUMENT);

  /* Clamped start in unit coordinates; a fixed axis maps to 0. */
  CHECK_OK(datamunge_optim_detail_normalize_start(start, 2, lower, upper, unit));
  CHECK(start[0] == 0.5 && start[1] == 2.0);
  CHECK(unit[0] == 0.75 && unit[1] == 0.0);
  /* An infinite width is normalized by halves. */
  start[0] = 0.0;
  CHECK_OK(datamunge_optim_detail_normalize_start(start, 1, wide_lo, wide_hi, unit));
  CHECK(unit[0] == 0.5);
  /* A nonfinite start fails after clamping the earlier axes. */
  start[0] = 5.0;
  start[1] = NAN;
  CHECK_STATUS(
      datamunge_optim_detail_normalize_start(start, 2, lower, upper, unit),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Boxed search requires a finite start");
  CHECK(start[0] == 1.0);

  start[0] = 0.25;
  CHECK_OK(datamunge_optim_detail_score(&f, start, 1, &value));
  CHECK(value == 0.25);
  start[0] = -HUGE_VAL;
  CHECK_STATUS(datamunge_optim_detail_score(&f, start, 1, &value), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Boxed search requires finite objective values");
  return check_finish();
}
