/** @file ops_test.c
 *  @brief Direct C execution of the model formulas with a small packed backend. */

#include <datamunge/nn/factorization_machine.h>
#include <datamunge/nn/federated_average.h>
#include <datamunge/nn/langevin.h>
#include <datamunge/nn/linear_prototypes.h>
#include <math.h>

#include "../check.h"

typedef struct formula_fixture {
  datamunge_nn_FormulaLayout layouts[3];
  double                     value[DATAMUNGE_NN_FORMULA_INPUT + 3][2];
  unsigned                   applied;
  unsigned                   fail_at;
} formula_fixture;

static datamunge_status layout(void* user, size_t slot, datamunge_nn_FormulaLayout* info) {
  const formula_fixture* f = user;
  *info                    = f->layouts[slot - DATAMUNGE_NN_FORMULA_INPUT];
  return DATAMUNGE_OK;
}

static datamunge_status apply(void* user, const datamunge_nn_FormulaStep* step) {
  formula_fixture* f = user;
  if (++f->applied == f->fail_at)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fixture primitive failed");
  const double* a         = f->value[step->lhs];
  const double* b         = f->value[step->rhs];
  double        result[2] = {0, 0};
  if (step->op == DATAMUNGE_NN_FORMULA_MATMUL) {
    result[0] = a[0] * b[0] + a[1] * b[1];
  } else {
    for (size_t i = 0; i < 2; ++i)
      switch (step->op) {
        case DATAMUNGE_NN_FORMULA_ADD:
          result[i] = a[i] + b[i];
          break;
        case DATAMUNGE_NN_FORMULA_SUBTRACT:
          result[i] = a[i] - b[i];
          break;
        case DATAMUNGE_NN_FORMULA_SUB_SCALAR:
          result[i] = a[i] - step->scalar;
          break;
        case DATAMUNGE_NN_FORMULA_SCALE_LEFT:
        case DATAMUNGE_NN_FORMULA_SCALE_RIGHT:
          result[i] = a[i] * step->scalar;
          break;
        case DATAMUNGE_NN_FORMULA_SQUARE:
          result[i] = a[i] * a[i];
          break;
        case DATAMUNGE_NN_FORMULA_SUM_LAST_KEEP:
          result[i] = a[i];
          break;
        case DATAMUNGE_NN_FORMULA_CLIP_UNIT:
          result[i] = fmin(fmax(a[i], 0.0), 1.0);
          break;
        case DATAMUNGE_NN_FORMULA_ZEROS_LIKE:
          result[i] = 0;
          break;
        case DATAMUNGE_NN_FORMULA_FULL_LIKE:
          result[i] = step->scalar;
          break;
        default:
          return DATAMUNGE_INVALID_ARGUMENT;
      }
  }
  f->value[step->dest][0] = result[0];
  f->value[step->dest][1] = result[1];
  return DATAMUNGE_OK;
}

int main(void) {
  const int64_t                    row[] = {1, 2}, column[] = {2, 1};
  const datamunge_nn_FormulaLayout rows = {{row, 2}, DATAMUNGE_NN_FLOAT64};
  formula_fixture                  f    = {
                          .layouts = {rows, {{column, 2}, DATAMUNGE_NN_FLOAT64}, rows},
                          .value   = {[DATAMUNGE_NN_FORMULA_INPUT] = {2, 3}, {4, 5}, {1, -1}},
  };
  const datamunge_nn_FormulaBackend backend = {&f, layout, apply};
  double*                           out     = f.value[DATAMUNGE_NN_FORMULA_RESULT];
  CHECK_OK(datamunge_nn_formula_run(NULL, NULL, 0));
  CHECK_OK(datamunge_nn_factorized_interactions(&backend));
  CHECK(out[0] == 120);
  f.layouts[1] = rows;
  CHECK(datamunge_nn_factorized_interactions(&backend) == DATAMUNGE_INVALID_ARGUMENT);

  CHECK_OK(datamunge_nn_stochastic_gradient_langevin_step(&backend, .25));
  CHECK(out[0] == 2 && out[1] == 1.875);
  CHECK(
      datamunge_nn_stochastic_gradient_langevin_step(&backend, NAN) == DATAMUNGE_INVALID_ARGUMENT);

  CHECK_OK(datamunge_nn_fit_linear_prototypes(&backend, 1.0, 0, .1));
  CHECK(out[0] == 0.5 && out[1] == 0.5);
  CHECK_OK(datamunge_nn_fit_linear_prototypes(&backend, 1.0, 2, .1));
  CHECK(fabs(out[0] - .88) < 1e-15 && out[1] == 1);
  CHECK(datamunge_nn_fit_linear_prototypes(&backend, 1.0, 1, 2.0) == DATAMUNGE_INVALID_ARGUMENT);

  CHECK_OK(datamunge_nn_stochastic_gradient_langevin_step(&backend, .01));
  CHECK(fabs(out[0] - 2.08) < 1e-15 && fabs(out[1] - 2.875) < 1e-15);
  CHECK_OK(datamunge_nn_fit_linear_prototypes(&backend, 1.0, 5, .1));
  CHECK(out[0] == 1 && out[1] == 1);

  const int64_t counts[] = {1, 3, 0};
  CHECK_OK(datamunge_nn_federated_average(&backend, counts, 3, 3));
  CHECK(out[0] == 3.5 && out[1] == 4.5);
  CHECK_OK(datamunge_nn_federated_average(&backend, counts, 2, 2));
  CHECK(out[0] == 3.5 && out[1] == 4.5);
  const int64_t large[] = {INT64_MAX, INT64_MAX};
  CHECK_OK(datamunge_nn_federated_average(&backend, large, 2, 2));
  CHECK(out[0] == 3.0 && out[1] == 4.0);
  CHECK(datamunge_nn_federated_average(&backend, counts, 2, 3) == DATAMUNGE_INVALID_ARGUMENT);
  const int64_t zero[] = {0, 0};
  CHECK(datamunge_nn_federated_average(&backend, zero, 2, 2) == DATAMUNGE_INVALID_ARGUMENT);
  f.applied = 0;
  f.fail_at = 2;
  CHECK(datamunge_nn_federated_average(&backend, counts, 3, 3) == DATAMUNGE_RUNTIME_ERROR);
  CHECK(f.applied == 2);
  return check_finish();
}
