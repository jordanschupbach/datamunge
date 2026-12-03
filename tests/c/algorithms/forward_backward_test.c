/** @file forward_backward_test.c
 *  @brief C tests for datamunge/algorithms/forward_backward.h. */
#include <datamunge/algorithms/forward_backward.h>
#include <math.h>

#include "../check.h"

int main(void) {
  double pi[2], a[4], e[6];
  size_t obs[DATAMUNGE_ALGORITHMS_HMM_EXAMPLE_OBSERVATIONS];
  datamunge_algorithms_forward_backward_example_model(pi, a, e);
  datamunge_algorithms_forward_backward_example_observations(obs);
  const double* arows[2] = {a, a + 2};
  const double* erows[2] = {e, e + 3};
  size_t aw[2] = {2, 2}, ew[2] = {3, 3};
  datamunge_algorithms_HiddenMarkovModel h = {pi, 2, arows, aw, 2, erows, ew, 2};
  CHECK_OK(datamunge_algorithms_hmm_validate(&h, obs, 14));

  datamunge_algorithms_ForwardBackwardResult r;
  datamunge_algorithms_ForwardBackwardWork w;
  CHECK_OK(datamunge_algorithms_forward_backward_work(&h, obs, 14, 0, &r, &w));
  CHECK(r.rows == 14 && r.cols == 2 && w.completed_forward_steps == 14 && w.forward_transition_terms == 13 * 4);
  int rows_sum = 1;
  for (size_t t = 0; t < 14; ++t) rows_sum &= fabs(r.gamma[2 * t] + r.gamma[2 * t + 1] - 1) < 1e-12;
  CHECK(rows_sum);
  const double ll = r.log_likelihood;
  datamunge_algorithms_ForwardBackwardResult_free(&r);

  /* Brute-force enumeration agrees on the first 8 symbols. */
  datamunge_algorithms_HmmPathEnumeration en;
  CHECK_OK(datamunge_algorithms_hmm_enumerate_paths(&h, obs, 8, 0, &en));
  CHECK(en.paths == 256 && en.best_count == 8 && en.rows == 8);
  CHECK_OK(datamunge_algorithms_forward_backward_work(&h, obs, 8, 0, &r, NULL));
  CHECK(fabs(r.log_likelihood - (double)en.log_likelihood) < 1e-12);
  CHECK(fabs(r.gamma[3] - (double)en.gamma[3]) < 1e-12);
  datamunge_algorithms_ForwardBackwardResult_free(&r);
  long double best = 0;
  CHECK_OK(datamunge_algorithms_hmm_path_probability(&h, obs, 8, en.best_states, 8, &best));
  CHECK(best == en.best_probability);
  datamunge_algorithms_HmmPathEnumeration_free(&en);
  CHECK(ll < 0);

  size_t q[2] = {0, 2};
  long double p = 0;
  CHECK_STATUS(datamunge_algorithms_hmm_path_probability(&h, obs, 2, q, 2, &p), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "HMM state ID out of range");
  CHECK_STATUS(datamunge_algorithms_hmm_path_probability(&h, obs, 2, q, 1, &p), DATAMUNGE_INVALID_ARGUMENT);

  size_t entries = 0, paths = 0;
  CHECK_OK(datamunge_algorithms_forward_backward_entries(2, 14, &entries));
  CHECK(entries == 4 * 14 + 3 * 28);
  CHECK_STATUS(datamunge_algorithms_forward_backward_work(&h, obs, 14, 100, &r, NULL), DATAMUNGE_LENGTH_ERROR);
  CHECK_OK(datamunge_algorithms_hmm_enumeration_paths(2, 10, &paths));
  CHECK(paths == 1024);
  CHECK_STATUS(datamunge_algorithms_hmm_enumeration_paths(2, 64, &paths), DATAMUNGE_LENGTH_ERROR);

  /* Impossible evidence: state 0 never emits symbol 2, state 1 is unreachable. */
  const double pi2[2] = {1, 0}, a2[4] = {1, 0, 0, 1}, e2[6] = {.5, .5, 0, 0, 0, 1};
  const double* a2r[2] = {a2, a2 + 2};
  const double* e2r[2] = {e2, e2 + 3};
  datamunge_algorithms_HiddenMarkovModel h2 = {pi2, 2, a2r, aw, 2, e2r, ew, 2};
  const size_t o2[3] = {0, 2, 1};
  CHECK_OK(datamunge_algorithms_forward_backward_work(&h2, o2, 3, 0, &r, &w));
  CHECK(isinf(r.log_likelihood) && r.log_likelihood < 0 && r.scale[1] == 0 && w.support_pair_visits == 4);
  datamunge_algorithms_ForwardBackwardResult_free(&r);

  /* Malformed and invalid. */
  ew[1] = 2;
  CHECK_STATUS(datamunge_algorithms_hmm_validate(&h, obs, 14), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "HMM emissions must be rectangular");
  ew[1] = 3;
  const size_t bad[1] = {3};
  CHECK_STATUS(datamunge_algorithms_hmm_validate(&h, bad, 1), DATAMUNGE_OUT_OF_RANGE);
  pi[0] = 0.7;
  CHECK_STATUS(datamunge_algorithms_hmm_validate(&h, obs, 14), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "HMM distribution must sum to1");
  return check_finish();
}
