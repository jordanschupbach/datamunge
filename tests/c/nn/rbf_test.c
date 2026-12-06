#include <datamunge/compute/context.h>
#include <datamunge/nn/dtype.h>
#include <datamunge/nn/rbf.h>
#include <float.h>

#include "../check.h"

typedef struct Value {
  double data[8];
  size_t shape[3];
  size_t count;
} Value;

typedef struct Backend {
  Value    values[DATAMUNGE_NN_RBF_SLOTS];
  unsigned live;
  size_t   checks;
  size_t   steps;
  size_t   fail_at;
} Backend;

static datamunge_status finite_values(void* user, size_t slot, bool* out) {
  Backend* backend = user;
  CHECK((backend->live & (1u << slot)) != 0);
  const Value* a = &backend->values[slot];
  *out           = true;
  for (size_t i = 0; i < a->count; ++i)
    *out = *out && isfinite(a->data[i]);
  ++backend->checks;
  return DATAMUNGE_OK;
}

static datamunge_status apply(void* user, const datamunge_nn_RbfStep* step) {
  Backend* backend = user;
  if (++backend->steps == backend->fail_at)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "test backend failure");
  CHECK(step->dest < DATAMUNGE_NN_RBF_SLOTS && step->dest >= 2);
  CHECK((backend->live & (1u << step->input)) != 0);
  CHECK((backend->live & (1u << step->dest)) == 0);
  const Value* a      = &backend->values[step->input];
  Value        result = *a;
  switch (step->op) {
    case DATAMUNGE_NN_RBF_RESHAPE:
      for (size_t i = 0; i < 3; ++i)
        result.shape[i] = (size_t)step->shape[i];
      break;
    case DATAMUNGE_NN_RBF_SUBTRACT: {
      CHECK((backend->live & (1u << step->other)) != 0);
      const Value* b = &backend->values[step->other];
      const size_t n = a->shape[0], k = b->shape[1], d = a->shape[2];
      result.shape[1] = k;
      result.count    = n * k * d;
      for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < k; ++j)
          for (size_t h = 0; h < d; ++h)
            result.data[(i * k + j) * d + h] = a->data[i * d + h] - b->data[j * d + h];
      break;
    }
    case DATAMUNGE_NN_RBF_DIVIDE:
      for (size_t i = 0; i < a->count; ++i)
        result.data[i] = a->data[i] / step->scalar;
      break;
    case DATAMUNGE_NN_RBF_SQUARE:
      for (size_t i = 0; i < a->count; ++i)
        result.data[i] = a->data[i] * a->data[i];
      break;
    case DATAMUNGE_NN_RBF_SUM_LAST:
      result.count    = a->shape[0] * a->shape[1];
      result.shape[2] = 0;
      for (size_t i = 0; i < result.count; ++i) {
        result.data[i] = 0;
        for (size_t j = 0; j < a->shape[2]; ++j)
          result.data[i] += a->data[i * a->shape[2] + j];
      }
      break;
    case DATAMUNGE_NN_RBF_SCALE:
      for (size_t i = 0; i < a->count; ++i)
        result.data[i] = a->data[i] * step->scalar;
      break;
    case DATAMUNGE_NN_RBF_EXP:
      for (size_t i = 0; i < a->count; ++i)
        result.data[i] = exp(a->data[i]);
      break;
  }
  backend->values[step->dest] = result;
  backend->live |= 1u << step->dest;
  return DATAMUNGE_OK;
}

static void discard(void* user, size_t slot) {
  Backend* backend = user;
  CHECK(slot >= 2 && (backend->live & (1u << slot)) != 0);
  backend->live &= ~(1u << slot);
}

int main(void) {
  const int64_t               dimensions[] = {2, 2};
  const datamunge_nn_RbfInput input = {dimensions, 2, DATAMUNGE_NN_FLOAT64, DATAMUNGE_COMPUTE_CPU};
  Backend                     data  = {
                           .values = {{.data = {0, 0, 2, 0}, .count = 4}, {.data = {0, 0, 2, 2}, .count = 4}},
                           .live = 3};
  const Backend                 initial = data;
  const datamunge_nn_RbfBackend backend = {&data, finite_values, apply, discard};
  size_t                        result  = 99;
  CHECK_OK(datamunge_nn_rbf_features(input, input, 2, 8, &backend, &result));
  CHECK(result == 9 && data.checks == 3 && data.steps == 8);
  CHECK((data.live & ((1u << 2) | (1u << 3) | (1u << 4) | (1u << 6))) == 0);
  const Value* features = &data.values[9];
  CHECK(features->count == 4 && features->shape[0] == 2 && features->shape[1] == 2);
  CHECK_NEAR(features->data[0], 1, 1e-15);
  CHECK_NEAR(features->data[1], exp(-1), 1e-15);
  CHECK_NEAR(features->data[2], exp(-.5), 1e-15);
  CHECK_NEAR(features->data[3], exp(-.5), 1e-15);

  data   = initial;
  result = 99;
  CHECK_STATUS(
      datamunge_nn_rbf_features(input, input, 2, 7, &backend, &result), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "rbf_features: intermediate element policy");
  CHECK(!data.checks && !data.steps && result == 99);
  const int64_t         huge[] = {INT64_MAX, 2};
  datamunge_nn_RbfInput bad    = input;
  bad.shape                    = huge;
  CHECK_STATUS(datamunge_nn_rbf_features(bad, input, 2, 0, &backend, &result), DATAMUNGE_OVERFLOW);
  bad         = input;
  bad.backend = DATAMUNGE_COMPUTE_VULKAN;
  CHECK_STATUS(
      datamunge_nn_rbf_features(bad, input, 2, 0, &backend, &result), DATAMUNGE_INVALID_ARGUMENT);
  bad       = input;
  bad.dtype = DATAMUNGE_NN_FLOAT32;
  CHECK_STATUS(
      datamunge_nn_rbf_features(bad, bad, DBL_MIN, 0, &backend, &result),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rbf_features: width not representable in Float32");
  CHECK_STATUS(
      datamunge_nn_rbf_features(bad, bad, DBL_MAX, 0, &backend, &result),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rbf_features: width not representable in Float32");

  data.values[0].data[1] = NAN;
  CHECK_STATUS(
      datamunge_nn_rbf_features(input, input, 2, 0, &backend, &result), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(data.checks == 1 && data.steps == 0 && result == 99);
  data                   = initial;
  data.values[0].data[1] = DBL_MAX;
  CHECK_STATUS(
      datamunge_nn_rbf_features(input, input, 2, 0, &backend, &result), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "rbf_features: normalized squared-distance range");
  CHECK(data.checks == 3 && data.steps == 6 && result == 99);

  data         = initial;
  data.fail_at = 3;
  CHECK_STATUS(
      datamunge_nn_rbf_features(input, input, 2, 0, &backend, &result), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "test backend failure");
  CHECK(data.checks == 2 && data.steps == 3 && result == 99);

  const int64_t               empty_dims[] = {0, 2};
  const datamunge_nn_RbfInput empty = {empty_dims, 2, DATAMUNGE_NN_FLOAT64, DATAMUNGE_COMPUTE_CPU};
  data                              = initial;
  data.values[1].count              = 0;
  CHECK_OK(datamunge_nn_rbf_features(input, empty, 2, 0, &backend, &result));
  CHECK(result == 9 && data.values[result].count == 0 && data.values[result].shape[0] == 2);
  return check_finish();
}
