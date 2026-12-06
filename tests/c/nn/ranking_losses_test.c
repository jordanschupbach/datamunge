/** @file ranking_losses_test.c
 *  @brief Direct C NDCG, stable sorting and detached formula execution. */

#include <datamunge/base/alloc.h>
#include <datamunge/nn/ranking_losses.h>
#include <math.h>
#include <string.h>

#include "../check.h"

typedef struct fixture {
  datamunge_nn_FormulaLayout layouts[2];
  double                     values[5];
  bool                       detached;
} fixture;

static datamunge_status layout(void* user, size_t slot, datamunge_nn_FormulaLayout* result) {
  *result = ((fixture*)user)->layouts[slot - DATAMUNGE_NN_FORMULA_INPUT];
  return DATAMUNGE_OK;
}

static datamunge_status apply(void* user, const datamunge_nn_FormulaStep* step) {
  fixture*     f = user;
  const double a = f->values[step->lhs], b = f->values[step->rhs];
  double       result;
  switch (step->op) {
    case DATAMUNGE_NN_FORMULA_DETACH:
      f->detached = true;
      result      = a;
      break;
    case DATAMUNGE_NN_FORMULA_SOFTMAX:
      result = 1;
      break;
    case DATAMUNGE_NN_FORMULA_LOG_SOFTMAX:
      result = 0;
      break;
    case DATAMUNGE_NN_FORMULA_EXPAND_LAST:
    case DATAMUNGE_NN_FORMULA_EXPAND_AXIS_ONE:
    case DATAMUNGE_NN_FORMULA_SUM_LAST:
    case DATAMUNGE_NN_FORMULA_SUM_LAST_TWO:
    case DATAMUNGE_NN_FORMULA_MEAN:
      result = a;
      break;
    case DATAMUNGE_NN_FORMULA_SUBTRACT:
      result = a - b;
      break;
    case DATAMUNGE_NN_FORMULA_NEGATE:
      result = -a;
      break;
    case DATAMUNGE_NN_FORMULA_SOFTPLUS:
      result = log1p(exp(a));
      break;
    case DATAMUNGE_NN_FORMULA_MULTIPLY:
      result = a * b;
      break;
    default:
      return DATAMUNGE_INVALID_ARGUMENT;
  }
  f->values[step->dest] = result;
  return DATAMUNGE_OK;
}

int main(void) {
  const double                     score_values[] = {2, 2, 0, 0, 0, 0};
  double                           grade_values[] = {2, 1, 0, 0, 0, 0};
  const int64_t                    shape[] = {2, 3}, reverse[] = {3, -1};
  const datamunge_nn_RankingMatrix scores = {
      score_values, {shape, reverse, 2, 2, sizeof score_values, DATAMUNGE_NN_FLOAT64}, true};
  const datamunge_nn_RankingMatrix grades = {
      grade_values, {shape, NULL, 2, 0, sizeof grade_values, DATAMUNGE_NN_FLOAT64}, true};
  double       ndcg, *weights = NULL;
  const double discount = 1 / log2(3.0);
  CHECK_OK(datamunge_nn_ranking_weights(scores, grades, true, &ndcg, &weights));
  CHECK(fabs(ndcg - 2.5 / (3 + discount)) < 1e-15);
  CHECK(weights && fabs(weights[1] - 1 / (3 + discount)) < 1e-15);
  if (weights)
    for (size_t i = 9; i < 18; ++i)
      CHECK(weights[i] == 0);
  datamunge_free(weights);
  weights = NULL;
  CHECK_OK(datamunge_nn_ranking_weights(scores, grades, false, &ndcg, &weights));
  CHECK(weights && weights[1] == 1 && weights[2] == 1 && weights[5] == 1 && weights[3] == 0);
  datamunge_free(weights);
  weights         = NULL;
  grade_values[1] = -1;
  CHECK(
      datamunge_nn_ranking_weights(scores, grades, false, &ndcg, &weights) ==
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(weights == NULL);
  CHECK(strcmp(datamunge_last_error(), "invalid ranking relevance grade") == 0);
  const double values[] = {1, 2, 1};
  int64_t      order[3];
  CHECK_OK(datamunge_nn_ranking_order(values, 3, order));
  CHECK(order[0] == 1 && order[1] == 0 && order[2] == 2);

  const int64_t                    singleton[] = {1, 1}, pairs[] = {1, 1, 1};
  const datamunge_nn_FormulaLayout scalar_score = {{singleton, 2}, DATAMUNGE_NN_FLOAT64};
  fixture                          f            = {
                                          .layouts = {scalar_score, {{pairs, 3}, DATAMUNGE_NN_FLOAT64}},
                                          .values  = {[DATAMUNGE_NN_FORMULA_INPUT + 1] = 1},
  };
  const datamunge_nn_FormulaBackend backend = {&f, layout, apply};
  CHECK_OK(datamunge_nn_pairwise_ranking_loss(&backend));
  CHECK(f.detached && fabs(f.values[0] - log(2.)) < 1e-15);
  f.detached   = false;
  f.layouts[1] = scalar_score;
  CHECK_OK(datamunge_nn_listnet_loss(&backend));
  CHECK(f.detached && f.values[0] == 0);
  return check_finish();
}
