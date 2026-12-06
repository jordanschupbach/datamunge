/** @file normalization_variants_test.c
 *  @brief Native normalization validation and backend scheduling tests. */

#include <datamunge/nn/normalization_variants.h>
#include <math.h>

#include "../check.h"

/** @brief Evaluate the functional RMS program on a single scalar per slot. */
static datamunge_status scalar_rms(void* user, const datamunge_nn_NormalizationStep* step) {
  double*      slots = user;
  const double a = slots[step->a], b = slots[step->b];
  switch (step->op) {
    case DATAMUNGE_NN_NV_MUL:
      slots[step->dst] = a * b;
      break;
    case DATAMUNGE_NN_NV_MEAN:
      slots[step->dst] = a;
      break;
    case DATAMUNGE_NN_NV_ADD_SCALAR:
      slots[step->dst] = a + step->number;
      break;
    case DATAMUNGE_NN_NV_RSQRT:
      slots[step->dst] = 1 / sqrt(a);
      break;
    default:
      return DATAMUNGE_INVALID_ARGUMENT;
  }
  return DATAMUNGE_OK;
}

/** @brief Track selected operations or intentionally end a formula early. */
typedef struct Recorder {
  datamunge_nn_NormalizationStep steps[16]; /**< Observed primitives. */
  size_t                         count;     /**< Number of calls. */
  size_t                         stop;      /**< Stop at this call if nonzero. */
} Recorder;

/** @brief Store a step, respecting the requested failure point. */
static datamunge_status record_step(void* user, const datamunge_nn_NormalizationStep* step) {
  Recorder* recorder = user;
  CHECK(recorder->count < 16);
  if (recorder->count >= 16)
    return DATAMUNGE_INVALID_ARGUMENT;
  recorder->steps[recorder->count++] = *step;
  return recorder->count == recorder->stop ? DATAMUNGE_NO_MEMORY : DATAMUNGE_OK;
}

/** @brief Check a native RMS formula and validation before dispatch. */
static void rms_formula(void) {
  double                       slots[DATAMUNGE_NN_NV_SLOTS] = {-3.0};
  const datamunge_nn_ShapeSpan unused                       = {NULL, 0};
  CHECK_OK(datamunge_nn_normalization_formula(
      DATAMUNGE_NN_NORMALIZE, unused, 1, false, 7, scalar_rms, slots));
  CHECK(slots[DATAMUNGE_NN_NV_RESULT] == -0.75);
  Recorder calls = {0};
  CHECK_STATUS(
      datamunge_nn_normalization_formula(
          DATAMUNGE_NN_NORMALIZE, unused, 0, false, 0, record_step, &calls),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_normalization_formula(
          DATAMUNGE_NN_NORMALIZE, unused, 1, false, -1, record_step, &calls),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_normalization_formula(
          DATAMUNGE_NN_NORMALIZE, unused, 1, false, NAN, record_step, &calls),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(calls.count == 0);
}

/** @brief Exercise parameter initialization, analytic Jacobian validation and backend failure. */
static void shape_and_parameters(void) {
  const int64_t                dims[] = {4, 9}, vector[] = {9};
  const datamunge_nn_ShapeSpan matrix = {dims, 2};
  Recorder                     calls  = {0};
  CHECK_OK(datamunge_nn_normalization_formula(
      DATAMUNGE_NN_SCALE_NORM, matrix, 0, false, 1e-5, record_step, &calls));
  CHECK(calls.count == 7 && calls.steps[0].op == DATAMUNGE_NN_NV_GAIN);
  CHECK(calls.steps[0].number == 3 && calls.steps[0].extent == 1);
  CHECK(calls.steps[6].dst == DATAMUNGE_NN_NV_RESULT);
  calls = (Recorder){.stop = 3};
  CHECK_STATUS(
      datamunge_nn_normalization_formula(
          DATAMUNGE_NN_DYNAMIC_TANH, matrix, 0, false, 0.25, record_step, &calls),
      DATAMUNGE_NO_MEMORY);
  CHECK(calls.count == 3 && calls.steps[0].op == DATAMUNGE_NN_NV_ALPHA);
  CHECK(calls.steps[0].number == 0.25 && calls.steps[0].extent == 1);
  CHECK(calls.steps[1].op == DATAMUNGE_NN_NV_GAMMA && calls.steps[1].extent == 9);
  CHECK(calls.steps[2].op == DATAMUNGE_NN_NV_BETA && calls.steps[2].extent == 9);
  calls = (Recorder){0};
  CHECK_STATUS(
      datamunge_nn_normalization_formula(
          DATAMUNGE_NN_LAYER_JACOBIAN, matrix, 0, true, 0, record_step, &calls),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(calls.count == 0);
  CHECK_OK(datamunge_nn_normalization_formula(
      DATAMUNGE_NN_RMS_JACOBIAN,
      (datamunge_nn_ShapeSpan){vector, 1},
      0,
      false,
      0.1,
      record_step,
      &calls));
  CHECK(calls.count == 11);
  CHECK(calls.steps[6].op == DATAMUNGE_NN_NV_EYE && calls.steps[6].extent == 9);
  CHECK(calls.steps[10].dst == DATAMUNGE_NN_NV_RESULT);
}

/** @brief Verify rank-bounded leading axes for weight standardization. */
static void weight_axes(void) {
  int64_t axes[] = {-1, -1, -1, -1};
  CHECK_OK(datamunge_nn_weight_standardize_axes(4, axes));
  CHECK(axes[0] == 0 && axes[1] == 1 && axes[2] == 2 && axes[3] == -1);
  CHECK_STATUS(datamunge_nn_weight_standardize_axes(1, axes), DATAMUNGE_INVALID_ARGUMENT);
}

int main(void) {
  rms_formula();
  shape_and_parameters();
  weight_axes();
  return check_finish();
}
