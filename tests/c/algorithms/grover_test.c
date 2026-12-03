/** @file grover_test.c
 *  @brief C tests for datamunge/algorithms/grover.h.
 */
#include "../check.h"

#include <datamunge/algorithms/grover.h>
#include <datamunge/base/alloc.h>
#include <math.h>

int main(void) {
  datamunge_algorithms_GroverResult r;
  CHECK_OK(datamunge_algorithms_grover(4, 6, &r));
  CHECK(r.measured == 6 && r.iterations == 3);
  CHECK(r.success_prob > 0.95);
  CHECK_STATUS(datamunge_algorithms_grover(3, 8, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Grover target outside state");
  CHECK_STATUS(datamunge_algorithms_grover(-1, 0, &r), DATAMUNGE_INVALID_ARGUMENT);

  const datamunge_algorithms_GroverOptions o = datamunge_algorithms_GroverOptions_default();
  CHECK(o.max_amplitudes == 1048576 && o.max_trace_entries == 1000000);
  datamunge_algorithms_GroverRun run;
  CHECK_OK(datamunge_algorithms_grover_run(3, 2, 2, o, &run));
  CHECK(run.size == 8 && run.result.measured == 2);
  CHECK(run.work.oracle_calls == 2 && run.work.hadamard_gates == 3 && run.work.hadamard_pairs == 12);
  CHECK(run.work.mean_terms == 16 && run.work.argmax_terms == 8);
  datamunge_algorithms_GroverRun_free(&run);
  const datamunge_algorithms_GroverOptions tiny = {4, 0};
  CHECK_STATUS(datamunge_algorithms_grover_run(3, 0, 1, tiny, &run), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Grover complete state limit");

  datamunge_algorithms_GroverTrace t;
  CHECK_OK(datamunge_algorithms_grover_trace(2, 3, 1, o, &t));
  CHECK(t.step_count == 1 && t.captured_entries == 4 + 1 * (2 * 4 + 1));
  CHECK_NEAR(t.initial[0].re, 0.5, 1e-15);
  CHECK_NEAR(t.steps[0].after_oracle[3].re, -0.5, 1e-15);
  CHECK_NEAR(t.steps[0].oracle_mean.re, 0.25, 1e-15);
  CHECK_NEAR(t.steps[0].marked_probability, 1.0, 1e-12);
  datamunge_algorithms_GroverTrace_free(&t);
  const datamunge_algorithms_GroverOptions capped = {0, 10};
  CHECK_STATUS(datamunge_algorithms_grover_trace(2, 3, 1, capped, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Grover complete capture limit");

  double* p = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_algorithms_grover_success_trace(2, 1, 2, &p, &count));
  CHECK(count == 3);
  CHECK_NEAR(p[0], 0.25, 1e-15);
  CHECK_NEAR(p[1], 1.0, 1e-12);
  datamunge_free(p);

  int k = -1;
  CHECK_OK(datamunge_algorithms_grover_first_peak_iterations(1, &k));
  CHECK(k == 0);
  CHECK_OK(datamunge_algorithms_grover_first_peak_iterations(10, &k));
  CHECK(k == 25);

  datamunge_algorithms_c128 s[4] = {{0.5, 0}, {0.5, 0}, {0.5, 0}, {0.5, 0}};
  CHECK_OK(datamunge_algorithms_grover_step(s, 4, 0));
  CHECK_NEAR(s[0].re, 1.0, 1e-15);
  CHECK_STATUS(datamunge_algorithms_grover_step(s, 4, 4), DATAMUNGE_INVALID_ARGUMENT);
  s[1].re = NAN;
  CHECK_STATUS(datamunge_algorithms_grover_step(s, 4, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Grover step state must be finite");
  datamunge_algorithms_c128 big[2] = {{1.7e308, 0}, {-1.7e308, 0}};
  CHECK_STATUS(datamunge_algorithms_grover_step(big, 2, 0), DATAMUNGE_OVERFLOW);
  return check_finish();
}
