/** @file attention_rollout_test.c
 *  @brief Execute residual rollout with a C backend for one batch, head and two tokens. */

#include <datamunge/nn/attention_rollout.h>
#include <math.h>
#include <string.h>

#include "../check.h"

typedef struct test_workspace {
  double slots[DATAMUNGE_NN_ROLLOUT_SLOTS][4];
  double transitions[2][4];
  double cumulative[2][4];
  size_t saved;
} test_workspace;

static datamunge_status load(void* user, size_t layer, datamunge_nn_AttentionLayout* layout) {
  static const int64_t shape[]      = {1, 1, 2, 2};
  static const double  weights[][4] = {{3, 1, 2, 2}, {1, 1, 2, 2}};
  test_workspace*      work         = user;
  memcpy(work->slots[DATAMUNGE_NN_ROLLOUT_LAYER], weights[layer], sizeof weights[layer]);
  *layout = (datamunge_nn_AttentionLayout){{shape, 4}, DATAMUNGE_NN_FLOAT64};
  return DATAMUNGE_OK;
}

static datamunge_status identity(void* user, int64_t tokens, int dtype) {
  test_workspace* work = user;
  CHECK(tokens == 2 && dtype == DATAMUNGE_NN_FLOAT64);
  work->slots[DATAMUNGE_NN_ROLLOUT_IDENTITY][0] = 1.0;
  work->slots[DATAMUNGE_NN_ROLLOUT_IDENTITY][3] = 1.0;
  return DATAMUNGE_OK;
}

static datamunge_status apply(
    void*                    user,
    datamunge_nn_RolloutOp   op,
    datamunge_nn_RolloutSlot dest,
    datamunge_nn_RolloutSlot lhs,
    datamunge_nn_RolloutSlot rhs) {
  test_workspace* work = user;
  const double*   a    = work->slots[lhs];
  const double*   b    = work->slots[rhs];
  double          result[4];
  for (size_t row = 0; row < 2; ++row)
    for (size_t col = 0; col < 2; ++col) {
      const size_t at = 2 * row + col;
      switch (op) {
        case DATAMUNGE_NN_ROLLOUT_MEAN_HEADS:
        case DATAMUNGE_NN_ROLLOUT_COPY:
          result[at] = a[at];
          break;
        case DATAMUNGE_NN_ROLLOUT_ADD:
          result[at] = a[at] + b[at];
          break;
        case DATAMUNGE_NN_ROLLOUT_SUM_KEEP_LAST:
          result[at] = a[2 * row] + a[2 * row + 1];
          break;
        case DATAMUNGE_NN_ROLLOUT_DIV:
          result[at] = a[at] / b[2 * row];
          break;
        case DATAMUNGE_NN_ROLLOUT_MATMUL:
          result[at] = a[2 * row] * b[col] + a[2 * row + 1] * b[2 + col];
          break;
        default:
          return DATAMUNGE_INVALID_ARGUMENT;
      }
    }
  memcpy(work->slots[dest], result, sizeof result);
  return DATAMUNGE_OK;
}

static datamunge_status save(void* user, size_t layer) {
  test_workspace* work = user;
  CHECK(layer == work->saved);
  ++work->saved;
  memcpy(
      work->transitions[layer],
      work->slots[DATAMUNGE_NN_ROLLOUT_TRANSITION],
      sizeof work->transitions[layer]);
  memcpy(
      work->cumulative[layer],
      work->slots[DATAMUNGE_NN_ROLLOUT_PRODUCT],
      sizeof work->cumulative[layer]);
  return DATAMUNGE_OK;
}

int main(void) {
  test_workspace                    work    = {0};
  const datamunge_nn_RolloutBackend backend = {&work, load, identity, apply, save};
  CHECK(datamunge_nn_attention_rollout(&backend, 0) == DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_nn_attention_rollout(&backend, 2));
  CHECK(work.saved == 2);
  CHECK(memcmp(work.cumulative[0], work.transitions[0], sizeof work.transitions[0]) == 0);
  CHECK(fabs(work.cumulative[1][0] - 2.0 / 3) < 1e-15);
  CHECK(fabs(work.cumulative[1][2] - 0.56) < 1e-15);
  return check_finish();
}
