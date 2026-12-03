/** @file optim_tour_cost_detail_test.c
 *  @brief C tests for the private src/datamunge/optim/tour_cost_detail.h. */
#include "../../../src/datamunge/optim/tour_cost_detail.h"

#include "../check.h"

int main(void) {
  const double r0[3] = {0, 2, 3}, r1[3] = {2, 0, 4}, r2[3] = {3, 4, 0};
  const double* rows[3] = {r0, r1, r2};
  const size_t sizes[3] = {3, 3, 3};
  long double minimum = 0;
  CHECK_OK(datamunge_optim_detail_validate_tour_costs(rows, sizes, 3, &minimum));
  CHECK(minimum == 2.0L);
  const size_t tour[3] = {0, 1, 2};
  CHECK(datamunge_optim_detail_tour_cost(rows, tour, 3) == 9.0L);
  const size_t two[2] = {0, 2};
  CHECK(datamunge_optim_detail_tour_cost(rows, two, 2) == 6.0L);

  CHECK_STATUS(datamunge_optim_detail_validate_tour_costs(rows, sizes, 2, &minimum), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Tour costs require at least three cities");
  const size_t ragged[3] = {3, 2, 3};
  CHECK_STATUS(datamunge_optim_detail_validate_tour_costs(rows, ragged, 3, &minimum), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Distances must be a square matrix");
  const double d1[3] = {1, 2, 3};
  const double* diag[3] = {d1, r1, r2};
  CHECK_STATUS(datamunge_optim_detail_validate_tour_costs(diag, sizes, 3, &minimum), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Distance diagonal must be zero");
  const double a0[3] = {0, 2, 5};
  const double* asym[3] = {a0, r1, r2};
  CHECK_STATUS(datamunge_optim_detail_validate_tour_costs(asym, sizes, 3, &minimum), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Distances must be positive, symmetric and finite for a tour");
  const double b0[3] = {0, 1e308, 3}, b1[3] = {1e308, 0, 4};
  const double* big[3] = {b0, b1, r2};
  CHECK_STATUS(datamunge_optim_detail_validate_tour_costs(big, sizes, 3, &minimum), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
