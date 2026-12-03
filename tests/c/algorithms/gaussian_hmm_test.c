/** @file gaussian_hmm_test.c
 *  @brief C tests for Gaussian HMMs and discrete HMM sampling. */
#include <datamunge/algorithms/gaussian_hmm.h>
#include "../check.h"

int main(void) {
  /* two well-separated regimes */
  double x[40];
  for (int t = 0; t < 40; ++t) x[t] = (t / 10) % 2 == 0 ? 0.1 * (t % 3) : 10.0 + 0.1 * (t % 3);
  datamunge_algorithms_GaussianHmm m;
  CHECK_OK(datamunge_algorithms_gaussian_hmm_initial(x, 40, 2, &m));
  CHECK(m.states == 2);
  CHECK(m.initial[0] == 0.5 && m.transition[0] == 0.8 && m.transition[1] == 0.2);
  CHECK(m.mean[0] < 1.0 && m.mean[1] > 9.0);
  CHECK(m.sd[0] == m.sd[1]);
  datamunge_algorithms_GaussianHmm bad;
  CHECK_STATUS(datamunge_algorithms_gaussian_hmm_initial(x, 0, 2, &bad), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gaussian_hmm_initial: need data and K > 0");
  datamunge_algorithms_GaussianHmm m2;
  CHECK_OK(datamunge_algorithms_gaussian_hmm_initial(x, 40, 1, &m2));
  CHECK(m2.transition[0] == 1.0);
  datamunge_algorithms_GaussianHmm_free(&m2);

  datamunge_algorithms_GaussianHmmFit fit;
  CHECK_OK(datamunge_algorithms_baum_welch_gaussian(x, 40, &m, NULL, &fit));
  CHECK(fit.iterations >= 1 && fit.history_count == fit.iterations);
  CHECK(fit.parameters == 1 + 2 + 4);
  CHECK_NEAR(fit.model.mean[0], 0.1, 0.01);
  CHECK_NEAR(fit.model.mean[1], 10.1, 0.01);
  for (size_t i = 1; i < fit.history_count; ++i) CHECK(fit.log_likelihood_history[i] >= fit.log_likelihood_history[i - 1] - 1e-9);
  CHECK(fit.log_likelihood >= fit.log_likelihood_history[fit.history_count - 1]);

  double post[80], ll = 0;
  CHECK_OK(datamunge_algorithms_gaussian_hmm_posteriors(&fit.model, x, 40, post, &ll));
  CHECK(ll == fit.log_likelihood);
  CHECK_NEAR(post[0] + post[1], 1.0, 1e-12);
  CHECK(post[0] > 0.999 && post[2 * 15 + 1] > 0.999);
  size_t path[40];
  CHECK_OK(datamunge_algorithms_gaussian_hmm_viterbi(&fit.model, x, 40, path));
  int ok = 1;
  for (int t = 0; t < 40; ++t) ok &= path[t] == (size_t)((t / 10) % 2);
  CHECK(ok);
  CHECK_STATUS(datamunge_algorithms_gaussian_hmm_posteriors(&fit.model, x, 0, post, &ll), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gaussian_hmm_posteriors: empty series");
  datamunge_algorithms_GaussianHmmFit bad_fit;
  CHECK_STATUS(datamunge_algorithms_baum_welch_gaussian(x, 1, &m, NULL, &bad_fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "baum_welch_gaussian: need at least two observations");
  datamunge_algorithms_GaussianHmm empty = {0, NULL, NULL, NULL, NULL};
  CHECK_STATUS(datamunge_algorithms_gaussian_hmm_viterbi(&empty, x, 40, path), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GaussianHmm: inconsistent sizes");
  datamunge_algorithms_GaussianHmmFit_free(&fit);
  datamunge_algorithms_GaussianHmm_free(&m);
  CHECK(m.initial == NULL);

  /* deterministic chain: always switch state, emit the state index */
  const double init[2] = {0.0, 1.0};
  const double r0[2] = {0.0, 1.0}, r1[2] = {1.0, 0.0};
  const double* rows[2] = {r0, r1};
  const size_t widths[2] = {2, 2};
  const double e0[2] = {1.0, 0.0}, e1[2] = {0.0, 1.0};
  const double* em[2] = {e0, e1};
  datamunge_algorithms_HiddenMarkovModel h = {init, 2, rows, widths, 2, em, widths, 2};
  datamunge_algorithms_HmmSample s;
  CHECK_OK(datamunge_algorithms_sample_hmm(&h, 6, 42, &s));
  CHECK(s.size == 6);
  ok = 1;
  for (size_t t = 0; t < 6; ++t) ok &= s.states[t] == (t + 1) % 2 && s.observations[t] == s.states[t];
  CHECK(ok);
  datamunge_algorithms_HmmSample_free(&s);
  CHECK_OK(datamunge_algorithms_sample_hmm(&h, 0, 42, &s));
  CHECK(s.size == 0 && s.states == NULL);
  h.emission_rows = 1;
  CHECK_STATUS(datamunge_algorithms_sample_hmm(&h, 3, 42, &s), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
