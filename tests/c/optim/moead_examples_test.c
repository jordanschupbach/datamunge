/** @file moead_examples_test.c
 *  @brief C tests for the ZDT1 and MOEA/D illustration helpers. */
#include <datamunge/optim/moead_examples.h>
#include <datamunge/base/alloc.h>
#include "../check.h"

int main(void) {
  datamunge_optim_ZDT1Objective f;
  CHECK_STATUS(datamunge_optim_ZDT1Objective_init(&f, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ZDT1Objective: at least two variables required");
  CHECK_OK(datamunge_optim_ZDT1Objective_init(&f, 2));
  double y[2];
  const double x[2] = {.25, 0};
  CHECK_OK(datamunge_optim_ZDT1Objective_evaluate(&f, x, 2, y));
  CHECK_NEAR(y[0], .25, 0);
  CHECK_NEAR(y[1], .5, 1e-15);
  const double bad[2] = {1.5, 0};
  CHECK_STATUS(datamunge_optim_ZDT1Objective_evaluate(&f, bad, 2, y), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ZDT1Objective: finite unit bounds required");
  CHECK_STATUS(datamunge_optim_ZDT1Objective_evaluate(&f, x, 1, y), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_optim_MultiObjectiveFunction table = datamunge_optim_ZDT1Objective_function(&f);
  const double* out = NULL;
  size_t size = 0;
  const double one[2] = {1, 0};
  CHECK_OK(table.evaluate(table.self, one, 2, &out, &size));
  CHECK(size == 2 && out == f.objectives && out[0] == 1 && out[1] == 0);

  double* front = NULL;
  CHECK_OK(datamunge_optim_zdt1_front(3, &front));
  CHECK(front[2] == .5 && front[4] == 1 && front[5] == 0);
  const double* objs[3] = {front, front + 2, front + 4};
  const size_t sizes[3] = {2, 2, 2};
  datamunge_optim_ZDT1FrontSummary s;
  CHECK_OK(datamunge_optim_zdt1_front_summary(objs, sizes, 3, &s));
  CHECK(s.points == 3 && s.min_f1 == 0 && s.max_f1 == 1);
  CHECK_NEAR(s.mean_gap, 0, 1e-16);
  datamunge_free(front);
  CHECK_STATUS(datamunge_optim_zdt1_front_summary(objs, sizes, 0, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_optim_zdt1_front(1, &front), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_optim_zdt1_front(1000001, &front), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "zdt1_front: point cap exceeded");

  datamunge_optim_MOEADDiscreteChoice c[DATAMUNGE_OPTIM_MOEAD_ORIGINAL_CHOICES];
  datamunge_optim_moead_original_choices(c);
  CHECK(c[0].objectives[0] == 0 && c[0].objectives[1] == 1);
  CHECK(c[4].objectives[0] == 1 && c[4].objectives[1] == 0);
  CHECK(c[2].objectives[0] == .25); /* ties with (.5, .293); first strict minimum wins */
  CHECK_NEAR(c[2].score, .25, 1e-16);
  return check_finish();
}
