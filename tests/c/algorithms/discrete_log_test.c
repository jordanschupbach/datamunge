/** @file discrete_log_test.c
 *  @brief C tests for datamunge/algorithms/discrete_log.h.
 */
#include "../check.h"

#include <datamunge/algorithms/discrete_log.h>

int main(void) {
  /* 5 generates Z_23^*: 5^7 = 17 (mod 23). */
  long long x = -2;
  CHECK_OK(datamunge_algorithms_pohlig_hellman_log(5, 17, 23, 22, &x));
  CHECK(x == 7);
  CHECK_OK(datamunge_algorithms_pollard_rho_log(5, 17, 23, 22, &x));
  CHECK(x == 7 || x == -1);
  CHECK_OK(datamunge_algorithms_pollard_rho_log(5, 1, 23, 22, &x));
  CHECK(x == 0);

  const datamunge_algorithms_DiscreteLogOptions d = datamunge_algorithms_DiscreteLogOptions_default();
  CHECK(d.max_operations == 1000000 && d.max_trace_records == 1000000 && d.max_attempts == 40);

  /* 2 has order 1018 modulo 1019; 2^777 mod 1019 by repeated doubling. */
  uint64_t h = 1;
  for (int i = 0; i < 777; ++i) h = (h * 2) % 1019;
  datamunge_algorithms_DiscreteLogRun run;
  CHECK_OK(datamunge_algorithms_pohlig_hellman_run(2, h, 1019, 1018, d, &run));
  CHECK(run.found && run.exponent == 777 && run.work.primality_calls == 1);
  CHECK_OK(datamunge_algorithms_pollard_rho_log_run(2, h, 1019, 1018, d, &run));
  CHECK(run.found && run.exponent == 777);
  CHECK(run.work.attempts >= 1 && run.work.collisions >= 1 && run.work.walk_updates % 3 == 0);

  datamunge_algorithms_RhoLogTrace rt;
  CHECK_OK(datamunge_algorithms_pollard_rho_log_trace(2, h, 1019, 1018, d, &rt));
  CHECK(rt.run.exponent == 777 && rt.step_count == rt.run.work.walk_updates);
  CHECK(rt.collision_count >= 1 && rt.collisions[rt.collision_count - 1].resolved);
  CHECK(rt.steps[0].iteration == 1 && !rt.steps[0].hare && rt.steps[1].hare);
  datamunge_algorithms_RhoLogTrace_free(&rt);
  CHECK(rt.steps == NULL);

  datamunge_algorithms_PohligHellmanTrace pt;
  CHECK_OK(datamunge_algorithms_pohlig_hellman_trace(2, h, 1019, 1018, d, &pt));
  CHECK(pt.factor_count == 2); /* 1018 = 2 * 509 */
  CHECK(pt.factors[0].prime == 2 && pt.factors[1].prime == 509 && pt.factors[1].power == 509);
  CHECK(pt.digit_count == 2 && pt.merge_count == 2);
  CHECK(pt.merges[1].after == 777 && pt.merges[1].combined_modulus == 1018);
  CHECK(pt.digits[0].digit == 1 && pt.digits[1].digit == 777 % 509);
  datamunge_algorithms_PohligHellmanTrace_free(&pt);

  datamunge_algorithms_RhoLogCollisionWalk w;
  CHECK_OK(datamunge_algorithms_pollard_rho_log_first_collision(2, h, 1019, 1018, 3, 1, 100000, d, &w));
  CHECK(w.collided && w.tortoise.value == w.hare.value && w.step_count == 3 * w.iterations);
  datamunge_algorithms_RhoLogCollisionWalk_free(&w);
  CHECK_OK(datamunge_algorithms_pollard_rho_log_first_collision(2, h, 1019, 1018, 3, 1, 0, d, &w));
  CHECK(!w.collided && w.iterations == 0 && w.step_count == 0);
  datamunge_algorithms_RhoLogCollisionWalk_free(&w);

  datamunge_algorithms_RhoLogCollisionStudy study[DATAMUNGE_ALGORITHMS_RHO_LOG_STUDY_ROWS];
  CHECK_OK(datamunge_algorithms_pollard_rho_log_collision_study(study));
  CHECK(study[0].prime == 1019 && study[0].base == 2 && study[5].prime == 50021 && study[5].trials == 40);
  CHECK(study[0].collided == 40 && study[0].mean_legacy_index == study[0].mean_iterations - 1.0);

  /* Errors. */
  CHECK_STATUS(datamunge_algorithms_pollard_rho_log(5, 17, 23, 5, &x), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "discrete-log modulus/order range");
  CHECK_STATUS(datamunge_algorithms_pollard_rho_log(5, 17, 21, 4, &x), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "discrete-log prime modulus required");
  CHECK_STATUS(datamunge_algorithms_pollard_rho_log(5, 17, 23, 11, &x), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "discrete-log subgroup membership");
  CHECK_STATUS(datamunge_algorithms_pohlig_hellman_log(4, 16, 23, 22, &x), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Pohlig-Hellman requires exact declared base order");
  datamunge_algorithms_DiscreteLogOptions tight = d;
  tight.max_operations = 3;
  CHECK_STATUS(datamunge_algorithms_pohlig_hellman_run(2, h, 1019, 1018, tight, &run), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "discrete-log selected operation policy");
  tight = d;
  tight.max_trace_records = 2;
  CHECK_STATUS(datamunge_algorithms_pollard_rho_log_trace(2, h, 1019, 1018, tight, &rt), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "discrete-log history policy");
  return check_finish();
}
