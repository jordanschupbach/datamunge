/** @file linear_counterfactual_test.c
 *  @brief Native bounded recourse and infeasible targets. */
#include <datamunge/nn/linear_counterfactual.h>
#include "../check.h"

int main(void) {
  const double input[] = {0, 0}, weight[] = {1, -1}, cost[] = {1, 3};
  const double lower[] = {0, -5}, upper[] = {3, 0};
  double result[2];
  bool feasible;
  CHECK_OK(datamunge_nn_linear_counterfactual(input, weight, cost, lower, upper, 2, 0, 2, result, &feasible));
  CHECK(feasible);
  CHECK_NEAR(result[0], 1.5, 1e-14);
  CHECK_NEAR(result[1], -0.5, 1e-14);
  CHECK_OK(datamunge_nn_linear_counterfactual(input, weight, cost, lower, upper, 2, 0, 7, result, &feasible));
  CHECK(feasible);
  CHECK_NEAR(result[0], 3, 1e-14);
  CHECK_NEAR(result[1], -4, 1e-14);
  CHECK_OK(datamunge_nn_linear_counterfactual(input, weight, cost, lower, upper, 2, 0, 8, result, &feasible));
  CHECK(feasible && result[0] == 3 && result[1] == -5);
  CHECK_OK(datamunge_nn_linear_counterfactual(input, weight, cost, lower, upper, 2, 0, 9, result, &feasible));
  CHECK(!feasible && result[0] == 3 && result[1] == -5);
  CHECK_OK(datamunge_nn_linear_counterfactual(input, weight, cost, lower, upper, 2, 1, 0, result, &feasible));
  CHECK(feasible && result[0] == 0 && result[1] == 0);
  CHECK_STATUS(datamunge_nn_linear_counterfactual(input, weight, (double[]){1, 0}, lower, upper, 2, 0, 1,
                                                result, &feasible), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
