/** @file permutation_moves_test.c
 *  @brief C tests for datamunge/optim/permutation_moves.h. */
#include <datamunge/optim/permutation_moves.h>

#include "../check.h"

/** @brief Whether t is a permutation of 0..n-1 (n <= 16). */
static int is_permutation(const size_t* t, size_t n) {
  int seen[16] = {0};
  for (size_t i = 0; i < n; ++i) {
    if (t[i] >= n || seen[t[i]]) return 0;
    seen[t[i]] = 1;
  }
  return 1;
}

int main(void) {
  size_t t[6] = {0, 1, 2, 3, 4, 5};
  CHECK_OK(datamunge_optim_apply_two_opt(t, 4, (datamunge_optim_TwoOptMove){1, 3}));
  CHECK(t[0] == 0 && t[1] == 2 && t[2] == 1 && t[3] == 3);

  size_t u[6] = {0, 1, 2, 3, 4, 5};
  datamunge_optim_ThreeOptMove m = {1, 3, 5, DATAMUNGE_OPTIM_THREE_OPT_EXCHANGE};
  CHECK_OK(datamunge_optim_apply_three_opt(u, 6, m));
  CHECK(u[0] == 0 && u[1] == 3 && u[2] == 4 && u[3] == 1 && u[4] == 2 && u[5] == 5);
  size_t v[6] = {0, 1, 2, 3, 4, 5};
  m.pattern = DATAMUNGE_OPTIM_THREE_OPT_REVERSE_BOTH;
  CHECK_OK(datamunge_optim_apply_three_opt(v, 6, m));
  CHECK(v[1] == 2 && v[2] == 1 && v[3] == 4 && v[4] == 3);
  size_t w[6] = {0, 1, 2, 3, 4, 5};
  m.pattern = DATAMUNGE_OPTIM_THREE_OPT_EXCHANGE_FIRST;
  CHECK_OK(datamunge_optim_apply_three_opt(w, 6, m));
  CHECK(w[1] == 3 && w[2] == 4 && w[3] == 2 && w[4] == 1);

  size_t x[6] = {0, 1, 2, 3, 4, 5};
  CHECK_STATUS(datamunge_optim_apply_two_opt(x, 6, (datamunge_optim_TwoOptMove){1, 6}), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "2-opt requires two nonadjacent edges");
  CHECK_STATUS(datamunge_optim_apply_three_opt(x, 6, (datamunge_optim_ThreeOptMove){1, 2, 4, 1}), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "3-opt requires three pairwise nonadjacent edges");
  CHECK_STATUS(datamunge_optim_apply_three_opt(x, 6, (datamunge_optim_ThreeOptMove){1, 3, 5, 7}), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Unknown 3-opt reconnection");
  for (size_t i = 0; i < 6; ++i) CHECK(x[i] == i);

  datamunge_random_SplitMix64 engine;
  datamunge_random_SplitMix64_seed(&engine, 17);
  datamunge_random_Source source = datamunge_random_SplitMix64_source(&engine);
  int found = 1;
  datamunge_optim_TwoOptMove two;
  CHECK_OK(datamunge_optim_sample_two_opt(3, &source, &found, &two));
  CHECK(found == 0);
  datamunge_optim_ThreeOptMove three;
  CHECK_OK(datamunge_optim_sample_three_opt(5, &source, &found, &three));
  CHECK(found == 0);
  for (int k = 0; k < 200; ++k) {
    size_t tour[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    CHECK_OK(datamunge_optim_sample_two_opt(9, &source, &found, &two));
    CHECK(found == 1 && two.first >= 1 && two.last <= 9 && two.last - two.first >= 2 && two.last - two.first <= 7);
    CHECK_OK(datamunge_optim_apply_two_opt(tour, 9, two));
    CHECK_OK(datamunge_optim_sample_three_opt(9, &source, &found, &three));
    CHECK(found == 1 && three.pattern >= 0 && three.pattern <= 3);
    CHECK_OK(datamunge_optim_apply_three_opt(tour, 9, three));
    CHECK(tour[0] == 0 && is_permutation(tour, 9));
  }
  return check_finish();
}
