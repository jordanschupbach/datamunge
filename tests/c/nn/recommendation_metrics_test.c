/** @file recommendation_metrics_test.c
 *  @brief Cutoff ordering, deterministic ties, filtered gains, and argument checks. */
#include <datamunge/nn/recommendation_metrics.h>

#include "../check.h"

/** @brief Check the heap, large cutoff workspace, and output padding. */
static void test_large_ranking(void) {
  enum { items = 300, queries = 42, max_k = 302 };
  double scores[items], grades[items], seen[items] = {0};
  for (int i = 0; i < items; ++i) {
    scores[i] = (double)(i % 3);
    grades[i] = 1.0;
  }
  int cutoffs[queries];
  for (int i = 0; i < queries; ++i) cutoffs[i] = i == 9 ? max_k : i + 1;
  int64_t ranked[max_k], eligible;
  double per_user[3 * queries], averages[3 * queries];
  CHECK_OK(datamunge_nn_recommendation_metrics(scores, grades, seen, 1, items, cutoffs, queries,
                                              ranked, per_user, averages, &eligible));
  CHECK(eligible == 1);
  for (int i = 0; i < items; ++i)
    CHECK(ranked[i] == 3 * (i % 100) + 2 - i / 100);
  CHECK(ranked[300] == -1 && ranked[301] == -1);
  for (int i = 0; i < 3 * queries; ++i) {
    CHECK(per_user[i] == 1.0);
    CHECK(averages[i] == 1.0);
  }
}

int main(void) {
  const double scores[] = {4,4,8,1, 0,-0.0,0,2, 1,3,2,4};
  const double grades[] = {0,2,30,1, 0,0,0,0, 1,0,0,0};
  const double seen[] = {0,0,1,0, 0,0,0,0, 1,1,1,1};
  const int cutoffs[] = {3,1,2,2,5};
  int64_t ranked[15], eligible, max_k;
  double per_user[45], averages[15];
  CHECK_OK(datamunge_nn_recommendation_max_cutoff(cutoffs, 5, &max_k));
  CHECK(max_k == 5);
  CHECK_OK(datamunge_nn_recommendation_metrics(scores, grades, seen, 3, 4, cutoffs, 5,
                                              ranked, per_user, averages, &eligible));
  CHECK(eligible == 1);
  const int64_t expected[] = {0,1,3,-1,-1, 3,0,1,2,-1, -1,-1,-1,-1,-1};
  CHECK(memcmp(ranked, expected, sizeof ranked) == 0);
  CHECK(per_user[3] == 0.0 && per_user[4] == 0.0 && per_user[5] == 0.0);
  CHECK(per_user[6] == 1.0 && per_user[8] == 0.5);
  CHECK_NEAR(per_user[7], (3.0 / log2(3.0)) / (3.0 + 1.0 / log2(3.0)), 1e-14);
  CHECK(memcmp(per_user + 6, per_user + 9, 3 * sizeof(double)) == 0);
  CHECK(memcmp(per_user, per_user + 12, 3 * sizeof(double)) == 0);
  CHECK(memcmp(averages, per_user, sizeof averages) == 0);
  for (int i = 15; i < 45; ++i) CHECK(isnan(per_user[i]));

  CHECK_STATUS(datamunge_nn_recommendation_max_cutoff((int[]){2,0}, 2, &max_k), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_recommendation_metrics(scores, grades, seen, INT64_MAX, 4, cutoffs, 5,
                                                   ranked, per_user, averages, &eligible), DATAMUNGE_OVERFLOW);
  CHECK_STATUS(datamunge_nn_recommendation_metrics(
                   scores, (double[]){0,0,0,0}, seen, 1, 4, cutoffs, 5, ranked, per_user, averages, &eligible),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "recommendation_metrics: no eligible user has a positive grade");
  CHECK_STATUS(datamunge_nn_recommendation_metrics(
                   scores, (double[]){0,0,0.25,0}, seen, 1, 4, cutoffs, 5, ranked, per_user, averages, &eligible),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "recommendation_metrics: invalid score, grade or mask");
  test_large_ranking();
  return check_finish();
}
