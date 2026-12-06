/** @file token_distribution_test.c
 *  @brief Native ranking, filtered mass and explicit-uniform sampling. */
#include <datamunge/nn/token_distribution.h>
#include "../check.h"

int main(void) {
  const double logits[] = {log(.4), log(.3), log(.2), log(.1)};
  int ids[4], token;
  double p[4], mass;
  size_t kept;
  CHECK_OK(datamunge_nn_filter_tokens(logits, 4, 1, 0, .6, p, ids, &kept, &mass));
  CHECK(kept == 2 && ids[0] == 0 && ids[1] == 1);
  CHECK_NEAR(mass, .7, 1e-15);
  CHECK_NEAR(p[0], .4 / .7, 1e-15);
  CHECK_NEAR(p[1], .3 / .7, 1e-15);
  CHECK(p[2] == 0 && p[3] == 0);
  CHECK_OK(datamunge_nn_draw_token(p, 4, .7, &token));
  CHECK(token == 1);
  CHECK_OK(datamunge_nn_draw_ranked_token(p, 4, (int[]){1, 0}, 2, .4, &token));
  CHECK(token == 1);
  CHECK_STATUS(datamunge_nn_draw_ranked_token(p, 4, (int[]){0, 0}, 2, .4, &token), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_draw_ranked_token(p, 4, (int[]){0, 2}, 2, .4, &token), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_nn_greedy_token((double[]){0, 1, 1, -INFINITY}, 4, &token));
  CHECK(token == 1);
  CHECK_STATUS(datamunge_nn_greedy_token((double[]){-INFINITY}, 1, &token), DATAMUNGE_INVALID_ARGUMENT);

  const size_t n = 131;
  double many_logits[131], many_probability[131];
  int order[131];
  for (size_t i = 0; i < n; ++i)
    many_logits[i] = (double)(i % 4);
  CHECK_OK(datamunge_nn_filter_tokens(many_logits, n, 1, 0, 1, many_probability, order, &kept, &mass));
  CHECK(kept == n);
  for (size_t i = 1; i < kept; ++i) {
    const int previous = order[i - 1], id = order[i];
    CHECK(many_logits[previous] > many_logits[id] ||
          (many_logits[previous] == many_logits[id] && previous < id));
  }
  return check_finish();
}
