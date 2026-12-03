/* C tests for ode/study (canonical decay, convergence, oscillator and Lorenz studies). */
#include <datamunge/ode/study.h>

#include "../check.h"

#include <math.h>
#include <string.h>

int main(void) {
  datamunge_ode_ODEAccuracyRow     rows[DATAMUNGE_ODE_DECAY_COMPARISON_ROWS];
  datamunge_ode_ODEOrderRow        order[DATAMUNGE_ODE_DECAY_STEP_ROWS];
  datamunge_ode_ODEOscillatorStudy osc;
  datamunge_ode_ODELorenzStudy     lorenz;
  size_t                           i;

  CHECK_OK(datamunge_ode_decay_comparison(rows));
  CHECK(strcmp(rows[0].name, "Euler") == 0 && strcmp(rows[5].name, "PECE4") == 0);
  CHECK(rows[3].options.method == DATAMUNGE_ODE_RK45 && rows[3].options.abs_tol == 1e-8);
  for (i = 0; i < DATAMUNGE_ODE_DECAY_COMPARISON_ROWS; ++i) {
    CHECK(rows[i].exact == exp(-2.0));
    CHECK(rows[i].solution.t[0] == 0.0 && rows[i].solution.t[rows[i].solution.size - 1] == 2.0);
  }
  CHECK(rows[0].absolute_error < 2e-3 && rows[0].absolute_error > 1e-4); /* first order */
  CHECK(rows[2].absolute_error < 1e-10);                                  /* RK4 */
  datamunge_ode_ODEAccuracyRows_free(rows, DATAMUNGE_ODE_DECAY_COMPARISON_ROWS);
  CHECK(rows[0].solution.t == NULL);

  CHECK_OK(datamunge_ode_decay_step_study(order));
  CHECK(order[0].step == .1 && order[5].step == .002);
  CHECK(order[0].euler_steps == 20 && order[0].euler_evaluations == 20 && order[0].rk4_evaluations == 80);
  /* Halving the step halves the Euler error (first order) and cuts RK4's by about 16. */
  CHECK_NEAR(order[0].euler_error / order[1].euler_error, 2.0, 0.1);
  CHECK_NEAR(order[0].rk4_error / order[1].rk4_error, 16.0, 1.0);

  CHECK_OK(datamunge_ode_harmonic_study(&osc));
  CHECK(osc.solution.size == 2001 && osc.position[0] == 1.0 && osc.velocity[0] == 0.0);
  CHECK(osc.max_energy_drift < 1e-8 && osc.max_state_error < 1e-7);
  CHECK_NEAR(osc.final_energy, 1.0, 1e-8);
  CHECK(osc.exact_velocity[osc.solution.size - 1] == -sin(osc.solution.t[osc.solution.size - 1]));
  datamunge_ode_ODEOscillatorStudy_free(&osc);
  CHECK(osc.position == NULL);
  datamunge_ode_ODEOscillatorStudy_free(NULL);

  CHECK_OK(datamunge_ode_lorenz_study(&lorenz));
  CHECK(lorenz.solution.size >= 5001 && lorenz.solution.t[lorenz.solution.size - 1] == 25.0 && lorenz.x[0] == 1.0 && lorenz.z[0] == 1.0);
  CHECK(lorenz.z[lorenz.solution.size - 1] == lorenz.solution.y[3 * (lorenz.solution.size - 1) + 2]);
  datamunge_ode_ODELorenzStudy_free(&lorenz);
  datamunge_ode_ODELorenzStudy_free(NULL);
  return check_finish();
}
