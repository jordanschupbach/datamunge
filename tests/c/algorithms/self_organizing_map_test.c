/** @file self_organizing_map_test.c
 *  @brief The C self-organizing map: plan, training work, history, BMU, quantization and errors. */
#include <datamunge/algorithms/self_organizing_map.h>

#include <math.h>

#include "../check.h"

int main(void) {
  static double inputs[480];
  int labels[240];
  double centers[6];
  CHECK_OK(datamunge_algorithms_som_three_blob_example(inputs, labels, centers));
  CHECK(centers[2] == 10 && labels[0] == 0 && labels[239] == 2 && fabs(inputs[478] - 4) < 2.5);

  datamunge_algorithms_SOMParameters p = datamunge_algorithms_SOMParameters_default();
  p.rows = 3;
  p.cols = 3;
  p.iterations = 200;
  datamunge_algorithms_SOMPlan plan;
  CHECK_OK(datamunge_algorithms_som_training_plan(inputs, 240, 2, p, datamunge_algorithms_SOMOptions_default(), &plan));
  CHECK(plan.iterations == 200 && plan.learning_rates[0] == 0.5 && plan.radii[0] == 1.5);
  CHECK(plan.initialization_indices[0] < 240 && plan.initial.weights[0] == inputs[2 * plan.initialization_indices[0]]);
  datamunge_algorithms_SOMPlan_free(&plan);
  datamunge_algorithms_SOMPlan_free(NULL);

  datamunge_algorithms_SOMRun r;
  CHECK_OK(datamunge_algorithms_som_train_run(inputs, 240, 2, p, datamunge_algorithms_SOMOptions_default(), 1, &r));
  CHECK(r.updates == 200 && r.distance_terms == 200 * 18 && r.steps_size == 200 && r.coordinate_updates > 0);
  CHECK(r.influence[r.steps[0].winner] == 1 && r.after[0] == r.before[18]);
  double qe = 0;
  CHECK_OK(datamunge_algorithms_som_quantization_error(&r.model, inputs, 240, &qe));
  CHECK(qe > 0 && qe < 3);
  size_t row = 9, col = 9;
  CHECK_OK(datamunge_algorithms_som_bmu(&r.model, inputs, &row, &col));
  CHECK(row < 3 && col < 3);
  datamunge_algorithms_SOMRun_free(&r);
  datamunge_algorithms_SOMRun_free(NULL);

  double d = 0;
  const double a[2] = {3, 1e150}, b[2] = {0, 1e150};
  CHECK_OK(datamunge_algorithms_som_sq_dist(a, b, 2, &d));
  CHECK(d == 9);
  const double c3[1] = {1e200}, z3[1] = {-1e200};
  CHECK_STATUS(datamunge_algorithms_som_sq_dist(c3, z3, 1, &d), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "SOM: squared-distance range");
  const double bad[1] = {INFINITY};
  CHECK_STATUS(datamunge_algorithms_som_sq_dist(bad, z3, 1, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SOM: finite distance input");
  size_t k = 0;
  CHECK_OK(datamunge_algorithms_som_index(3, 4, 2, 3, &k));
  CHECK(k == 11);
  CHECK_STATUS(datamunge_algorithms_som_index(3, 4, 3, 0, &k), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "SOM: grid address");

  p.learning_rate = 1.5;
  CHECK_STATUS(datamunge_algorithms_som_train_run(inputs, 240, 2, p, datamunge_algorithms_SOMOptions_default(), 0, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SOM: data/controls");
  p.learning_rate = .5;
  datamunge_algorithms_SOMOptions o = datamunge_algorithms_SOMOptions_default();
  o.max_trace_entries = 100;
  CHECK_STATUS(datamunge_algorithms_som_train_run(inputs, 240, 2, p, o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SOM: complete geometry policy");
  inputs[5] = NAN;
  CHECK_STATUS(datamunge_algorithms_som_train_run(inputs, 240, 2, p, datamunge_algorithms_SOMOptions_default(), 0, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SOM: finite data required");
  return check_finish();
}
