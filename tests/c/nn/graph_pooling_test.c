/** @file graph_pooling_test.c
 *  @brief Run native graph pooling formulas with small dense C matrices. */

#include <datamunge/nn/graph_pooling.h>
#include <math.h>

#include "../check.h"

enum { X = DATAMUNGE_NN_FORMULA_INPUT, A, THIRD };
typedef struct block {
  double  data[4];
  int64_t dimensions[3];
  size_t  rank;
  int     dtype;
} block;

typedef struct fixture {
  block slots[THIRD + 1];
} fixture;

static datamunge_status layout(void* user, size_t slot, datamunge_nn_FormulaLayout* out) {
  const fixture* f = user;
  const block*   b = &f->slots[slot];
  *out             = (datamunge_nn_FormulaLayout){{b->dimensions, b->rank}, b->dtype};
  return DATAMUNGE_OK;
}

static datamunge_status apply(void* user, const datamunge_nn_FormulaStep* step) {
  fixture*     f   = user;
  const block* a   = &f->slots[step->lhs];
  const block* b   = &f->slots[step->rhs];
  block        out = *a;
  if (step->op == DATAMUNGE_NN_FORMULA_MATMUL || step->op == DATAMUNGE_NN_FORMULA_MATMUL_NT) {
    const bool    transposed = step->op == DATAMUNGE_NN_FORMULA_MATMUL_NT;
    const int64_t columns    = b->dimensions[transposed ? 1 : 2];
    out.dimensions[2]        = columns;
    for (int64_t i = 0; i < a->dimensions[1]; ++i)
      for (int64_t j = 0; j < columns; ++j) {
        double sum = 0;
        for (int64_t k = 0; k < a->dimensions[2]; ++k) {
          const int64_t index = transposed ? j * b->dimensions[2] + k : k * columns + j;
          sum += a->data[i * a->dimensions[2] + k] * b->data[index];
        }
        out.data[i * columns + j] = sum;
      }
  } else if (step->op == DATAMUNGE_NN_FORMULA_TANH) {
    out.data[0] = tanh(a->data[0]);
    out.data[1] = tanh(a->data[1]);
  } else if (step->op == DATAMUNGE_NN_FORMULA_EXPAND_LAST) {
    out.rank          = 3;
    out.dimensions[2] = 1;
  } else if (step->op == DATAMUNGE_NN_FORMULA_MULTIPLY) {
    out.data[0] = a->data[0] * b->data[0];
    out.data[1] = a->data[1] * b->data[1];
  } else {
    return DATAMUNGE_INVALID_ARGUMENT;
  }
  f->slots[step->dest] = out;
  return DATAMUNGE_OK;
}

static datamunge_status top_indices(void* user, size_t dest, size_t scores, int64_t keep) {
  fixture*      f      = user;
  const double* values = f->slots[scores].data;
  CHECK(keep == 1);
  f->slots[dest] = (block){{values[0] >= values[1] ? 0 : 1}, {1, 1}, 2, DATAMUNGE_NN_INT64};
  return DATAMUNGE_OK;
}

static datamunge_status one_hot(void* user, size_t dest, size_t indices, int64_t depth, int dtype) {
  fixture* f = user;
  CHECK(depth == 2);
  const int64_t index        = (int64_t)f->slots[indices].data[0];
  f->slots[dest]             = (block){{0}, {1, 1, 2}, 3, dtype};
  f->slots[dest].data[index] = 1;
  return DATAMUNGE_OK;
}

int main(void) {
  fixture f = {
      .slots =
          {
              [X]     = {{2, 4}, {1, 2, 1}, 3, DATAMUNGE_NN_FLOAT64},
              [A]     = {{1, 2, 3, 4}, {1, 2, 2}, 3, DATAMUNGE_NN_FLOAT64},
              [THIRD] = {{.25, .75}, {1, 1, 2}, 3, DATAMUNGE_NN_FLOAT64},
          },
  };
  const datamunge_nn_GraphPoolBackend backend   = {{&f, layout, apply}, top_indices, one_hot};
  const double*                       pooled    = f.slots[DATAMUNGE_NN_FORMULA_RESULT].data;
  const double*                       adjacency = f.slots[DATAMUNGE_NN_FORMULA_TEMP].data;
  const double*                       selection = f.slots[DATAMUNGE_NN_FORMULA_AUX].data;
  CHECK_OK(datamunge_nn_coarsen_graph(&backend.tensor));
  CHECK(pooled[0] == 3.5 && adjacency[0] == 3.25);
  f.slots[THIRD] = (block){{0, 1}, {1, 2}, 2, DATAMUNGE_NN_FLOAT64};
  CHECK_OK(datamunge_nn_graph_topk_pool(&backend, 1));
  CHECK(fabs(pooled[0] - 4 * tanh(1)) < 1e-14 && adjacency[0] == 4 && selection[1] == 1);
  f.slots[THIRD].data[0] = 1;
  CHECK_OK(datamunge_nn_graph_topk_pool(&backend, 1));
  CHECK(selection[0] == 1 && adjacency[0] == 1);
  CHECK(datamunge_nn_graph_topk_pool(&backend, 3) == DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
