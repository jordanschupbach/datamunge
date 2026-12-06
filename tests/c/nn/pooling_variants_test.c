/** @file pooling_variants_test.c
 *  @brief Tests for native window plans, adaptive visits, and binomial weights. */

#include <datamunge/nn/pooling_variants.h>

#include "../check.h"

/** @brief Saved window bounds and callback termination state. */
typedef struct VisitedCells {
  int64_t ranges[6][4]; /**< Recorded half-open spatial ranges. */
  bool    row_ends[6];  /**< Whether each cell ends its row. */
  size_t  count;        /**< Calls already recorded. */
  size_t  stop_at;      /**< Count at which to reject a visit, or zero. */
} VisitedCells;

/** @brief Record each visit, optionally returning an error after a chosen call. */
static datamunge_status
collect(void* user, int64_t h0, int64_t h1, int64_t w0, int64_t w1, bool last) {
  VisitedCells* cells = user;
  const size_t  i     = cells->count++;
  CHECK(i < 6);
  if (i >= 6)
    return DATAMUNGE_INVALID_ARGUMENT;
  cells->ranges[i][0] = h0;
  cells->ranges[i][1] = h1;
  cells->ranges[i][2] = w0;
  cells->ranges[i][3] = w1;
  cells->row_ends[i]  = last;
  return cells->count == cells->stop_at ? DATAMUNGE_INVALID_ARGUMENT : DATAMUNGE_OK;
}

/** @brief Validate overlapping rectangular and large-extent adaptive grids. */
static void adaptive_visits(void) {
  const int64_t shape[] = {1, 5, 7, 1};
  VisitedCells  visits  = {0};
  CHECK_OK(datamunge_nn_adaptive_pool_visit(
      (datamunge_nn_ShapeSpan){shape, 4}, 3, 2, false, collect, &visits));
  CHECK(visits.count == 6);
  const int64_t expected[][4] = {
      {0, 2, 0, 4}, {0, 2, 3, 7}, {1, 4, 0, 4}, {1, 4, 3, 7}, {3, 5, 0, 4}, {3, 5, 3, 7}};
  for (size_t i = 0; i < visits.count; ++i) {
    for (size_t d = 0; d < 4; ++d)
      CHECK(visits.ranges[i][d] == expected[i][d]);
    CHECK(visits.row_ends[i] == (i % 2 != 0));
  }
  visits = (VisitedCells){.stop_at = 2};
  CHECK_STATUS(
      datamunge_nn_adaptive_pool_visit(
          (datamunge_nn_ShapeSpan){shape, 4}, 3, 2, true, collect, &visits),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(visits.count == 2);
  const int64_t large[] = {0, INT64_MAX, 1, 1};
  const int64_t thirds  = INT64_MAX / 3;
  visits                = (VisitedCells){0};
  CHECK_OK(datamunge_nn_adaptive_pool_visit(
      (datamunge_nn_ShapeSpan){large, 4}, 3, 1, false, collect, &visits));
  CHECK(visits.count == 3);
  CHECK(visits.ranges[0][0] == 0 && visits.ranges[0][1] == thirds + 1);
  CHECK(visits.ranges[1][0] == thirds && visits.ranges[1][1] == 2 * thirds + 1);
  CHECK(visits.ranges[2][0] == 2 * thirds && visits.ranges[2][1] == INT64_MAX);
}

/** @brief Check both padding conventions and a rejected empty log-sum-exp output. */
static void window_plans(void) {
  const int64_t                dims[] = {2, 5, 4, 3}, single[] = {1, 1, 1, 1};
  const datamunge_nn_ShapeSpan shape = {dims, 4};
  datamunge_nn_PoolWindowPlan  plan;
  CHECK_OK(datamunge_nn_logsumexp_pool_plan(shape, 2, 2, DATAMUNGE_NN_CONV_SAME, &plan));
  CHECK(plan.out_height == 3 && plan.out_width == 2 && plan.bottom == 1);
  CHECK(plan.top == 0 && plan.left == 0 && plan.right == 0);
  CHECK_OK(datamunge_nn_logsumexp_pool_plan(shape, 2, 2, DATAMUNGE_NN_CONV_VALID, &plan));
  CHECK(plan.out_height == 2 && plan.out_width == 2 && plan.bottom == 0);
  CHECK_STATUS(
      datamunge_nn_logsumexp_pool_plan(shape, 8, 1, DATAMUNGE_NN_CONV_VALID, &plan),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_logsumexp_pool_plan(shape, INT64_MAX, 1, DATAMUNGE_NN_CONV_SAME, &plan),
      DATAMUNGE_OVERFLOW);
  bool reflect;
  CHECK_OK(datamunge_nn_blur_pool_plan(shape, 2, 3, &plan, &reflect));
  CHECK(reflect && plan.top == 1 && plan.bottom == 1 && plan.left == 0 && plan.right == 1);
  CHECK_OK(datamunge_nn_blur_pool_plan((datamunge_nn_ShapeSpan){single, 4}, 2, 3, &plan, &reflect));
  CHECK(!reflect && plan.top == 1 && plan.bottom == 1 && plan.out_height == 1);
  CHECK_OK(datamunge_nn_blur_pool_plan(shape, INT64_MAX, 1, &plan, &reflect));
  CHECK(reflect && plan.out_height == 1 && plan.out_width == 1 && plan.top == 0);
}

/** @brief Verify exact normalized weights and adjacent channel layout. */
static void binomial_weights(void) {
  const double expected[] = {1, 2, 1, 2, 4, 2, 1, 2, 1};
  double       f[18];
  CHECK_OK(datamunge_nn_blur_pool_weights(3, 2, f));
  for (size_t i = 0; i < 9; ++i)
    CHECK(f[2 * i] == expected[i] / 16 && f[2 * i + 1] == f[2 * i]);
  CHECK_OK(datamunge_nn_blur_pool_weights(7, 0, NULL));
  CHECK_STATUS(datamunge_nn_blur_pool_weights(8, 1, f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_blur_pool_weights(7, INT64_MAX, f), DATAMUNGE_OVERFLOW);
}

int main(void) {
  adaptive_visits();
  window_plans();
  binomial_weights();
  return check_finish();
}
