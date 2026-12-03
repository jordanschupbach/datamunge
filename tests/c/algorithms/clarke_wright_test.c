/* C tests for datamunge/algorithms/clarke_wright.h. */
#include "../check.h"

#include <datamunge/algorithms/clarke_wright.h>

int main(void) {
  /* Depot at the origin, two customers on each side: capacity 2 joins each side's pair. */
  const double xy[10] = {0, 0, 1, 0, 2, 0, -1, 0, -2, 0};
  const double demand[5] = {0, 1, 1, 1, 1};
  const datamunge_algorithms_ClarkeWrightOptions none = {0, 0, 0};
  datamunge_algorithms_VehicleRoutes r;
  CHECK_OK(datamunge_algorithms_clarke_wright_savings(xy, 5, demand, 5, 2, 0, none, &r));
  CHECK(r.route_count == 2 && r.offsets[2] == 8);
  CHECK(r.vertices[0] == 0 && r.vertices[3] == 0 && r.vertices[4] == 0 && r.vertices[7] == 0);
  CHECK_NEAR(r.total_distance, 8, 1e-12);

  datamunge_algorithms_VehicleRouteEvaluation e;
  CHECK_OK(datamunge_algorithms_evaluate_vehicle_routes(xy, 5, demand, 5, 2, r.vertices, r.offsets, r.route_count, 0, &e));
  CHECK(e.feasible && e.route_count == 2 && e.route_loads[0] == 2 && e.total_distance == 8);
  datamunge_algorithms_VehicleRouteEvaluation_free(&e);
  datamunge_algorithms_VehicleRoutes_free(&r);

  const size_t bad_v[4] = {0, 1, 1, 0}, bad_o[2] = {0, 4};
  CHECK_OK(datamunge_algorithms_evaluate_vehicle_routes(xy, 5, demand, 5, 1, bad_v, bad_o, 1, 0, &e));
  CHECK(!e.feasible && e.repeated_visits == 1 && e.missing_customers == 3 && e.overloaded_routes == 1);
  datamunge_algorithms_VehicleRouteEvaluation_free(&e);
  const size_t out_v[3] = {0, 9, 0}, out_o[2] = {0, 3};
  CHECK_STATUS(datamunge_algorithms_evaluate_vehicle_routes(xy, 5, demand, 5, 1, out_v, out_o, 1, 0, &e),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "vehicle routes: invalid vertex");

  datamunge_algorithms_ClarkeWrightTrace t;
  CHECK_OK(datamunge_algorithms_clarke_wright_trace(xy, 5, demand, 5, 2, 0, none, &t));
  CHECK(t.step_count == 6 && t.work.savings_pairs == 6 && t.work.endpoint_slot_visits == 24 && t.work.merges == 2);
  CHECK(t.steps[0].saving >= t.steps[1].saving && t.steps[5].saving >= -1e-12L);
  CHECK(t.route_loads[0] == 2 && t.route_loads[1] == 2);
  CHECK(t.accounting_residual == 0);
  CHECK(t.work.distance_evaluations == 4 + 6 + 6);
  datamunge_algorithms_ClarkeWrightTrace_free(&t);

  const datamunge_algorithms_ClarkeWrightOptions cap = {5, 0, 0};
  CHECK_STATUS(datamunge_algorithms_clarke_wright_savings(xy, 5, demand, 5, 2, 0, cap, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "clarke_wright: complete work cap exceeded");
  const datamunge_algorithms_ClarkeWrightOptions rec = {0, 0, 5};
  CHECK_OK(datamunge_algorithms_clarke_wright_savings(xy, 5, demand, 5, 2, 0, rec, &r));
  datamunge_algorithms_VehicleRoutes_free(&r);
  CHECK_STATUS(datamunge_algorithms_clarke_wright_trace(xy, 5, demand, 5, 2, 0, rec, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "clarke_wright: complete record cap exceeded");
  CHECK_STATUS(datamunge_algorithms_clarke_wright_savings(xy, 5, demand, 4, 2, 0, none, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "clarke_wright: invalid shape, depot or capacity");
  CHECK_STATUS(datamunge_algorithms_clarke_wright_savings(xy, 5, demand, 5, 0.5, 0, none, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "clarke_wright: invalid coordinate or demand");
  return check_finish();
}
