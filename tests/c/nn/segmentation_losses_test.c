/** @file segmentation_losses_test.c
 *  @brief Exercise direct C distance transforms and singleton segmentation formulas. */

#include <datamunge/base/alloc.h>
#include <datamunge/nn/segmentation_losses.h>
#include <math.h>

#include "../check.h"

typedef struct value {
  double values[2];
  size_t count;
} value;

typedef struct fixture {
  value slots[DATAMUNGE_NN_SEGMENTATION_SLOTS];
} fixture;

static datamunge_status layout(void* user, size_t slot, datamunge_nn_FormulaLayout* out) {
  (void)user;
  static const int64_t pixels[] = {1, 2}, labels[] = {1};
  if (slot == DATAMUNGE_NN_SEGMENTATION_INPUT)
    *out = (datamunge_nn_FormulaLayout){{pixels, 2}, DATAMUNGE_NN_FLOAT64};
  else
    *out = (datamunge_nn_FormulaLayout){{labels, 1}, DATAMUNGE_NN_INT64};
  return DATAMUNGE_OK;
}

static datamunge_status read_scalar(void* user, size_t slot, double* out) {
  *out = ((fixture*)user)->slots[slot].values[0];
  return DATAMUNGE_OK;
}

static datamunge_status apply(void* user, const datamunge_nn_SegmentationStep* s) {
  fixture*     f      = user;
  const value* a      = &f->slots[s->a];
  const value* b      = &f->slots[s->b];
  value        result = {{0, 0}, a->count > b->count ? a->count : b->count};
  for (size_t i = 0; i < result.count; ++i) {
    const double x = a->values[a->count == 1 ? 0 : i];
    const double y = b->values[b->count == 1 ? 0 : i];
    switch (s->op) {
      case DATAMUNGE_NN_SEGMENTATION_FLATTEN:
      case DATAMUNGE_NN_SEGMENTATION_CAST_LIKE:
      case DATAMUNGE_NN_SEGMENTATION_FLOAT_SORT_INPUT:
      case DATAMUNGE_NN_SEGMENTATION_DETACH:
      case DATAMUNGE_NN_SEGMENTATION_CUMSUM:
      case DATAMUNGE_NN_SEGMENTATION_GATHER:
        result = *a;
        break;
      case DATAMUNGE_NN_SEGMENTATION_COLUMN:
        result = (value){{a->values[s->index]}, 1};
        break;
      case DATAMUNGE_NN_SEGMENTATION_GE_NUMBER:
        result.values[i] = x >= s->number;
        break;
      case DATAMUNGE_NN_SEGMENTATION_LE_NUMBER:
        result.values[i] = x <= s->number;
        break;
      case DATAMUNGE_NN_SEGMENTATION_LT_NUMBER:
        result.values[i] = x < s->number;
        break;
      case DATAMUNGE_NN_SEGMENTATION_EQ_NUMBER:
        result.values[i] = x == s->number;
        break;
      case DATAMUNGE_NN_SEGMENTATION_AND:
        result.values[i] = x != 0 && y != 0;
        break;
      case DATAMUNGE_NN_SEGMENTATION_ALL:
        result = (value){{a->values[0] != 0 && (a->count == 1 || a->values[1] != 0)}, 1};
        break;
      case DATAMUNGE_NN_SEGMENTATION_ADD:
        result.values[i] = x + y;
        break;
      case DATAMUNGE_NN_SEGMENTATION_SUBTRACT:
        result.values[i] = x - y;
        break;
      case DATAMUNGE_NN_SEGMENTATION_MULTIPLY:
        result.values[i] = x * y;
        break;
      case DATAMUNGE_NN_SEGMENTATION_DIVIDE:
        result.values[i] = x / y;
        break;
      case DATAMUNGE_NN_SEGMENTATION_ADD_NUMBER:
        result.values[i] = x + s->number;
        break;
      case DATAMUNGE_NN_SEGMENTATION_NUMBER_SUB:
        result.values[i] = s->number - x;
        break;
      case DATAMUNGE_NN_SEGMENTATION_SCALE_LEFT:
      case DATAMUNGE_NN_SEGMENTATION_SCALE_RIGHT:
        result.values[i] = x * s->number;
        break;
      case DATAMUNGE_NN_SEGMENTATION_DIVIDE_NUMBER:
        result.values[i] = x / s->number;
        break;
      case DATAMUNGE_NN_SEGMENTATION_SUM:
        result = (value){{a->values[0] + (a->count == 2 ? a->values[1] : 0)}, 1};
        break;
      case DATAMUNGE_NN_SEGMENTATION_MEAN:
        result =
            (value){{(a->values[0] + (a->count == 2 ? a->values[1] : 0)) / (double)a->count}, 1};
        break;
      case DATAMUNGE_NN_SEGMENTATION_ABS:
        result.values[i] = fabs(x);
        break;
      case DATAMUNGE_NN_SEGMENTATION_SORT_DESC:
      case DATAMUNGE_NN_SEGMENTATION_ZEROS_ONE:
        result = (value){{0}, 1};
        break;
      case DATAMUNGE_NN_SEGMENTATION_FULL:
        result = (value){{s->number}, 1};
        break;
      case DATAMUNGE_NN_SEGMENTATION_MAXIMUM:
        result.values[i] = fmax(x, y);
        break;
      case DATAMUNGE_NN_SEGMENTATION_PREFIX:
        result = (value){{0}, 0};
        break;
      case DATAMUNGE_NN_SEGMENTATION_CONCAT:
        result = *a;
        break;
      default:
        return DATAMUNGE_INVALID_ARGUMENT;
    }
  }
  f->slots[s->dest] = result;
  return DATAMUNGE_OK;
}

static void objectives(void) {
  fixture f = {
      .slots = {
          [DATAMUNGE_NN_SEGMENTATION_INPUT]  = {{.2, .8}, 2},
          [DATAMUNGE_NN_SEGMENTATION_TARGET] = {{1}, 1},
      }};
  const datamunge_nn_SegmentationBackend backend = {&f, layout, apply, read_scalar};
  const double*                          loss    = f.slots[DATAMUNGE_NN_SEGMENTATION_RESULT].values;
  CHECK_OK(datamunge_nn_soft_dice_loss(&backend, 2, 1, 1e-6));
  CHECK(fabs(*loss - (1. - (.8 + 1e-6) / (.9 + 1e-6))) < 1e-15);
  CHECK_OK(datamunge_nn_soft_tversky_loss(&backend, 2, .3, .7, 1, 1e-6));
  CHECK(fabs(*loss - (1. - (.8 + 1e-6) / (.94 + 1e-6))) < 1e-15);
  CHECK_OK(datamunge_nn_lovasz_softmax_loss(&backend, 2, 1));
  CHECK(fabs(*loss - .2) < 1e-15);
  f.slots[DATAMUNGE_NN_SEGMENTATION_TARGET].values[0] = 255;
  CHECK_OK(datamunge_nn_soft_dice_loss(&backend, 2, 1, 1e-6));
  CHECK(*loss == 0);
  CHECK_OK(datamunge_nn_lovasz_softmax_loss(&backend, 2, 1));
  CHECK(*loss == 0);
  f.slots[DATAMUNGE_NN_SEGMENTATION_INPUT].values[0] = NAN;
  CHECK(datamunge_nn_soft_dice_loss(&backend, 2, 1, 1e-6) == DATAMUNGE_INVALID_ARGUMENT);
}

static void distances(void) {
  const int64_t                       line[] = {4}, backward[] = {-1};
  const float                         cost[] = {INFINITY, -1, INFINITY, 3};
  const datamunge_nn_SegmentationView one    = {
      cost, {line, backward, 1, 3, sizeof cost, DATAMUNGE_NN_FLOAT32}, true};
  double* squared = NULL;
  CHECK_OK(datamunge_nn_segmentation_squared_distance_1d(one, &squared));
  CHECK(squared && squared[0] == 3 && squared[1] == 0 && squared[2] == -1 && squared[3] == 0);
  datamunge_free(squared);
  const int64_t                       raster[] = {2, 3}, strides[] = {3, -1};
  const bool                          seed[] = {false, false, true, false, false, false};
  const datamunge_nn_SegmentationView two    = {
      seed, {raster, strides, 2, 2, sizeof seed, DATAMUNGE_NN_BOOL}, true};
  CHECK_OK(datamunge_nn_segmentation_squared_distance_2d(two, &squared));
  CHECK(squared && squared[0] == 0 && squared[2] == 4 && squared[5] == 5);
  datamunge_free(squared);

  const int64_t                       shape[]  = {1, 3, 3};
  const int32_t                       labels[] = {0, 0, 0, 0, 1, 0, 255, 0, 0};
  const datamunge_nn_SegmentationView mask     = {
      labels, {shape, NULL, 3, 0, sizeof labels, DATAMUNGE_NN_INT32}, true};
  float* maps = NULL;
  CHECK_OK(datamunge_nn_segmentation_signed_boundary_distances(mask, 3, &maps));
  CHECK(maps && maps[0] == sqrtf(2) && maps[8] == 0 && maps[12] == 0);
  for (size_t i = 1; maps && i < 18; i += 2)
    CHECK(maps[i] == 0);
  datamunge_free(maps);
}

int main(void) {
  objectives();
  distances();
  return check_finish();
}
