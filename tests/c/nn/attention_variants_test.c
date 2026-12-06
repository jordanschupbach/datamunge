/** @file attention_variants_test.c
 *  @brief Tests for the native local attention mask. */

#include <datamunge/nn/attention_variants.h>
#include <math.h>
#include <string.h>

#include "../check.h"

/** @brief A scalar model of the primitive backend for tensors with every extent equal to one. */
static datamunge_status scalar_step(void* user, const datamunge_nn_VariantStep* step) {
  double*      slots = user;
  const double a = slots[step->lhs], b = slots[step->rhs];
  double       result;
  switch (step->op) {
    case DATAMUNGE_NN_VARIANT_SWAP:
    case DATAMUNGE_NN_VARIANT_SUM:
    case DATAMUNGE_NN_VARIANT_SUM_KEEP:
    case DATAMUNGE_NN_VARIANT_EXPAND:
    case DATAMUNGE_NN_VARIANT_SQUEEZE:
    case DATAMUNGE_NN_VARIANT_CUMSUM:
    case DATAMUNGE_NN_VARIANT_NARROW:
      result = a;
      break;
    case DATAMUNGE_NN_VARIANT_MATMUL:
    case DATAMUNGE_NN_VARIANT_MUL:
      result = a * b;
      break;
    case DATAMUNGE_NN_VARIANT_DIV:
      result = a / b;
      break;
    case DATAMUNGE_NN_VARIANT_SUB:
      result = a - b;
      break;
    case DATAMUNGE_NN_VARIANT_ADD_SCALAR:
      result = a + step->number;
      break;
    case DATAMUNGE_NN_VARIANT_SCALE:
      result = a * step->number;
      break;
    case DATAMUNGE_NN_VARIANT_ELU:
      result = a >= 0 ? a : expm1(a);
      break;
    case DATAMUNGE_NN_VARIANT_SQUARE:
      result = a * a;
      break;
    case DATAMUNGE_NN_VARIANT_SQRT:
      result = sqrt(a);
      break;
    case DATAMUNGE_NN_VARIANT_EXP:
      result = exp(a);
      break;
    case DATAMUNGE_NN_VARIANT_LOG:
      result = log(a);
      break;
    case DATAMUNGE_NN_VARIANT_NEG:
      result = -a;
      break;
    case DATAMUNGE_NN_VARIANT_GREATER:
      result = a > step->number;
      break;
    case DATAMUNGE_NN_VARIANT_WHERE:
      result = a != 0.0 ? b : step->number;
      break;
    case DATAMUNGE_NN_VARIANT_ORTHOGONAL:
      result = 1.0;
      break;
    case DATAMUNGE_NN_VARIANT_NORMAL:
      result = -3.0;
      break;
    default:
      return DATAMUNGE_INVALID_ARGUMENT;
  }
  slots[step->dest] = result;
  return DATAMUNGE_OK;
}

static void variant_formulas(void) {
  const int64_t                     dims[]                            = {1, 1};
  const datamunge_nn_ShapeSpan      shape                             = {dims, 2};
  double                            slots[DATAMUNGE_NN_VARIANT_SLOTS] = {2, 3, 4};
  const datamunge_nn_VariantBackend backend                           = {slots, scalar_step};
  CHECK_OK(datamunge_nn_kernel_attention(&backend, shape, shape, shape, false, 2));
  CHECK(slots[DATAMUNGE_NN_VARIANT_OUT] == 3.0);
  CHECK_OK(datamunge_nn_kernel_attention(&backend, shape, shape, shape, true, 2));
  CHECK(slots[DATAMUNGE_NN_VARIANT_OUT] == 3.0);
  CHECK_OK(datamunge_nn_positive_random_features(&backend, shape, shape, 1));
  CHECK(slots[DATAMUNGE_NN_VARIANT_OUT] == exp(4.0));
  slots[DATAMUNGE_NN_VARIANT_X] = -1.0;
  CHECK_OK(datamunge_nn_elu_feature_map(&backend));
  CHECK(fabs(slots[DATAMUNGE_NN_VARIANT_OUT] - exp(-1.0)) < 1e-15);
  slots[DATAMUNGE_NN_VARIANT_X] = 0.5;
  CHECK_OK(datamunge_nn_attention_entropy(&backend));
  CHECK(slots[DATAMUNGE_NN_VARIANT_OUT] == -0.5 * log(0.5));
  CHECK_OK(datamunge_nn_orthogonal_gaussian_projection(&backend, 1, 1));
  CHECK(slots[DATAMUNGE_NN_VARIANT_OUT] == 3.0);
}

int main(void) {
  variant_formulas();
  bool keep[25];
  for (int64_t queries = 0; queries <= 5; ++queries)
    for (int64_t keys = 0; keys <= 5; ++keys)
      for (int64_t width = 1; width <= 6; ++width)
        for (int causal = 0; causal <= 1; ++causal) {
          CHECK_OK(datamunge_nn_local_keep_mask(queries, keys, width, causal != 0, keep));
          for (int64_t i = 0; i < queries; ++i)
            for (int64_t j = 0; j < keys; ++j) {
              const int64_t distance = i + keys - queries - j;
              CHECK(
                  keep[i * keys + j] ==
                  (distance < width && distance > -width && (!causal || distance >= 0)));
            }
        }
  CHECK_OK(datamunge_nn_local_keep_mask(0, INT64_MAX, 1, true, NULL));
  CHECK(datamunge_nn_local_keep_mask(-1, 1, 0, true, NULL) == DATAMUNGE_INVALID_ARGUMENT);
  CHECK(strcmp(datamunge_last_error(), "local_keep_mask: window must be at least 1") == 0);
  CHECK(datamunge_nn_local_keep_mask(1, 1, INT64_MAX, true, keep) == DATAMUNGE_INVALID_ARGUMENT);
  CHECK(datamunge_nn_local_keep_mask(INT64_MAX, 2, 1, true, keep) == DATAMUNGE_OVERFLOW);
  CHECK(datamunge_nn_local_keep_mask(1, 1, 1, true, NULL) == DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
