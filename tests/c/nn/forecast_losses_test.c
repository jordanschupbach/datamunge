/** @file forecast_losses_test.c
 *  @brief Direct C evaluation of the forecast formulas with a one-row backend. */

#include <datamunge/nn/forecast_losses.h>
#include <math.h>

#include "../check.h"

typedef struct fixture {
  double                     slots[6][3];
  datamunge_nn_FormulaLayout layouts[6];
} fixture;

static datamunge_status layout(void* user, size_t slot, datamunge_nn_FormulaLayout* result) {
  *result = ((fixture*)user)->layouts[slot];
  return DATAMUNGE_OK;
}

static datamunge_status apply(void* user, const datamunge_nn_FormulaStep* step) {
  fixture*      f = user;
  const double* a = f->slots[step->lhs];
  const double* b = f->slots[step->rhs];
  for (size_t i = 0; i < 3; ++i) {
    double value;
    switch (step->op) {
      case DATAMUNGE_NN_FORMULA_SOFTPLUS:
        value = log1p(exp(a[i]));
        break;
      case DATAMUNGE_NN_FORMULA_ADD:
        value = a[i] + b[i];
        break;
      case DATAMUNGE_NN_FORMULA_SUBTRACT:
        value = a[i] - b[i];
        break;
      case DATAMUNGE_NN_FORMULA_SUB_SCALAR:
        value = a[i] - step->scalar;
        break;
      case DATAMUNGE_NN_FORMULA_MULTIPLY:
        value = a[i] * b[i];
        break;
      case DATAMUNGE_NN_FORMULA_MAXIMUM:
        value = fmax(a[i], b[i]);
        break;
      case DATAMUNGE_NN_FORMULA_MEAN:
        f->slots[step->dest][0] = (a[0] + a[1] + a[2]) / 3;
        return DATAMUNGE_OK;
      default:
        return DATAMUNGE_INVALID_ARGUMENT;
    }
    f->slots[step->dest][i] = value;
  }
  return DATAMUNGE_OK;
}

static datamunge_status
column(void* user, size_t dest, size_t source, int64_t rows, int64_t column) {
  fixture* f = user;
  CHECK(rows == 1);
  for (size_t i = 0; i < 3; ++i)
    f->slots[dest][i] = f->slots[source][column];
  return DATAMUNGE_OK;
}

static datamunge_status join(void* user, size_t dest, size_t lower, size_t center, size_t upper) {
  fixture* f        = user;
  f->slots[dest][0] = f->slots[lower][0];
  f->slots[dest][1] = f->slots[center][0];
  f->slots[dest][2] = f->slots[upper][0];
  return DATAMUNGE_OK;
}

int main(void) {
  enum { X = DATAMUNGE_NN_FORMULA_INPUT, ACTUAL, LEVEL };
  const int64_t raw[] = {1, 3}, actual[] = {1, 1}, level[] = {3};
  fixture       f = {
            .slots = {[X] = {1, 0, 0}},
            .layouts =
          {
              [X]      = {{raw, 2}, DATAMUNGE_NN_FLOAT64},
              [ACTUAL] = {{actual, 2}, DATAMUNGE_NN_FLOAT64},
              [LEVEL]  = {{level, 1}, DATAMUNGE_NN_FLOAT64},
          },
  };
  const datamunge_nn_ForecastBackend backend = {{&f, layout, apply}, column, join};
  double*                            out     = f.slots[DATAMUNGE_NN_FORMULA_RESULT];
  CHECK_OK(datamunge_nn_ordered_quantile_forecast(&backend, true));
  CHECK(fabs(out[0] - (1 - log(2.0))) < 1e-15 && out[1] == 1);
  CHECK(fabs(out[2] - (1 + log(2.0))) < 1e-15);
  CHECK(datamunge_nn_ordered_quantile_forecast(&backend, false) == DATAMUNGE_INVALID_ARGUMENT);

  double                          levels[] = {.9, .5, .1};
  const int64_t                   stride[] = {-1};
  const datamunge_nn_TensorLayout vector   = {
      level, stride, 1, 2, sizeof levels, DATAMUNGE_NN_FLOAT64};
  f.slots[X][0] = 0;
  f.slots[X][1] = 2;
  f.slots[X][2] = 4;
  for (size_t i = 0; i < 3; ++i) {
    f.slots[ACTUAL][i] = 2;
    f.slots[LEVEL][i]  = levels[2 - i];
  }
  CHECK_OK(datamunge_nn_quantile_forecast_loss(&backend.tensor, true, levels, vector));
  CHECK(fabs(out[0] - .4 / 3.) < 1e-15);
  levels[0] = 1.0;
  CHECK(
      datamunge_nn_quantile_forecast_loss(&backend.tensor, true, levels, vector) ==
      DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
