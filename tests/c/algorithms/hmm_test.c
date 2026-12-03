/** @file hmm_test.c
 *  @brief The C Baum-Welch API: monotone likelihood, stochastic rows, untouched degenerate
 *         inputs and errors. */
#include <datamunge/algorithms/hmm.h>
#include <math.h>

#include "../check.h"

int main(void) {
  double initial[2] = {0.6, 0.4};
  double t0[2] = {0.7, 0.3}, t1[2] = {0.4, 0.6};
  double e0[3] = {0.5, 0.4, 0.1}, e1[3] = {0.1, 0.3, 0.6};
  double* const trans[2] = {t0, t1};
  double* const emit[2] = {e0, e1};
  const size_t tw[2] = {2, 2}, ew[2] = {3, 3};
  datamunge_algorithms_BaumWelchModel m = {initial, 2, trans, tw, 2, emit, ew, 2};
  const size_t s0[] = {0, 1, 2, 2, 1, 0, 0, 2}, s1[] = {2, 2, 2, 1};
  const size_t* seqs[3] = {s0, s1, NULL};
  const size_t lens[3] = {8, 4, 0};
  datamunge_algorithms_BaumWelchRun r;
  CHECK_OK(datamunge_algorithms_baum_welch(seqs, lens, 3, &m, 50, -1.0, &r));
  CHECK(r.iterations == 50 && r.history_count == 50);
  for (size_t i = 1; i < r.history_count; ++i) CHECK(r.log_likelihood_history[i] >= r.log_likelihood_history[i - 1] - 1e-12);
  CHECK_NEAR(initial[0] + initial[1], 1.0, 1e-12);
  for (size_t i = 0; i < 2; ++i) {
    CHECK_NEAR(trans[i][0] + trans[i][1], 1.0, 1e-12);
    CHECK_NEAR(emit[i][0] + emit[i][1] + emit[i][2], 1.0, 1e-12);
  }
  datamunge_algorithms_BaumWelchRun_free(&r);
  CHECK(r.log_likelihood_history == NULL);

  /* Tolerance stop after the second iteration at the latest when converged. */
  CHECK_OK(datamunge_algorithms_baum_welch(seqs, lens, 3, &m, 100, 1.0, &r));
  CHECK(r.iterations == 2);
  datamunge_algorithms_BaumWelchRun_free(&r);

  /* Only empty sequences: history of zeros, model untouched. */
  const double before = t0[0];
  CHECK_OK(datamunge_algorithms_baum_welch(seqs + 2, lens + 2, 1, &m, 3, 1e-6, &r));
  CHECK(r.iterations == 2 && r.log_likelihood_history[0] == 0.0 && t0[0] == before);
  datamunge_algorithms_BaumWelchRun_free(&r);
  CHECK_OK(datamunge_algorithms_baum_welch(seqs, lens, 0, &m, 3, 1e-6, &r));
  CHECK(r.iterations == 0 && r.log_likelihood_history == NULL);

  const size_t bad[] = {0, 3};
  const size_t* bs[1] = {bad};
  const size_t bl[1] = {2};
  CHECK_STATUS(datamunge_algorithms_baum_welch(bs, bl, 1, &m, 3, 1e-6, &r), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "hmm: observation symbol out of range");
  const size_t badw[2] = {2, 1};
  datamunge_algorithms_BaumWelchModel ragged = {initial, 2, trans, badw, 2, emit, ew, 2};
  CHECK_STATUS(datamunge_algorithms_baum_welch(seqs, lens, 1, &ragged, 3, 1e-6, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(r.log_likelihood_history == NULL);
  datamunge_algorithms_BaumWelchRun_free(NULL);
  return check_finish();
}
