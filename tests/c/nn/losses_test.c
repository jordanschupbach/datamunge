#include <datamunge/nn/losses.h>

#include "../check.h"

typedef struct Value {
  double  data[3];
  int64_t dims[2];
  size_t  rank;
} Value;

typedef struct Workspace {
  Value  values[DATAMUNGE_NN_LOSS_SLOTS];
  size_t calls;
  size_t fail_on;
  size_t discards;
} Workspace;

static datamunge_status shape(void* user, size_t slot, const int64_t** dims, size_t* rank) {
  const Value* value = &((Workspace*)user)->values[slot];
  *dims              = value->dims;
  *rank              = value->rank;
  return DATAMUNGE_OK;
}

static datamunge_status apply(void* user, size_t dest, datamunge_nn_LossStep step) {
  Workspace* workspace = user;
  if (++workspace->calls == workspace->fail_on)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "test backend failure");
  CHECK(dest >= 4 && dest < DATAMUNGE_NN_LOSS_SLOTS);
  CHECK(step.a < dest && step.b < dest && step.c < dest);
  const Value* a     = &workspace->values[step.a];
  const Value* b     = &workspace->values[step.b];
  const Value* c     = &workspace->values[step.c];
  Value        out   = *a;
  const size_t count = a->rank ? (size_t)a->dims[0] : 1;
  if (step.op == DATAMUNGE_NN_LOSS_OP_ONE_HOT) {
    CHECK(step.integer == 3 && !a->rank);
    out                          = (Value){.dims = {3}, .rank = 1};
    out.data[(size_t)a->data[0]] = 1;
  } else if (
      step.op == DATAMUNGE_NN_LOSS_OP_SUM || step.op == DATAMUNGE_NN_LOSS_OP_SUM_AXIS ||
      step.op == DATAMUNGE_NN_LOSS_OP_MEAN) {
    out = (Value){0};
    for (size_t i = 0; i < count; ++i)
      out.data[0] += a->data[i];
    if (step.op == DATAMUNGE_NN_LOSS_OP_MEAN)
      out.data[0] /= (double)count;
  } else if (step.op == DATAMUNGE_NN_LOSS_OP_LOG_SOFTMAX) {
    CHECK(step.integer == 0 || step.integer == -1);
    double z = 0;
    for (size_t i = 0; i < count; ++i)
      z += exp(a->data[i]);
    for (size_t i = 0; i < count; ++i)
      out.data[i] -= log(z);
  } else {
    for (size_t i = 0; i < count; ++i) {
      const double x = a->data[i], y = b->data[i], n = step.number;
      double*      r = &out.data[i];
      switch (step.op) {
        case DATAMUNGE_NN_LOSS_OP_ADD:
          *r = x + y;
          break;
        case DATAMUNGE_NN_LOSS_OP_SUBTRACT:
          *r = x - y;
          break;
        case DATAMUNGE_NN_LOSS_OP_MULTIPLY:
          *r = x * y;
          break;
        case DATAMUNGE_NN_LOSS_OP_DIVIDE:
          *r = x / y;
          break;
        case DATAMUNGE_NN_LOSS_OP_ADD_NUMBER:
          *r = x + n;
          break;
        case DATAMUNGE_NN_LOSS_OP_SUB_NUMBER:
          *r = x - n;
          break;
        case DATAMUNGE_NN_LOSS_OP_NUMBER_SUB:
          *r = n - x;
          break;
        case DATAMUNGE_NN_LOSS_OP_SCALE:
          *r = x * n;
          break;
        case DATAMUNGE_NN_LOSS_OP_CAST_LIKE:
          break;
        case DATAMUNGE_NN_LOSS_OP_NEGATE:
          *r = -x;
          break;
        case DATAMUNGE_NN_LOSS_OP_NONNEGATIVE:
          *r = x >= 0;
          break;
        case DATAMUNGE_NN_LOSS_OP_WHERE:
          *r = x ? y : c->data[i];
          break;
        case DATAMUNGE_NN_LOSS_OP_EXP:
          *r = exp(x);
          break;
        case DATAMUNGE_NN_LOSS_OP_LOG1P:
          *r = log1p(x);
          break;
        case DATAMUNGE_NN_LOSS_OP_ABS:
          *r = fabs(x);
          break;
        case DATAMUNGE_NN_LOSS_OP_MINIMUM:
          *r = fmin(x, n);
          break;
        case DATAMUNGE_NN_LOSS_OP_SQUARE:
          *r = x * x;
          break;
        case DATAMUNGE_NN_LOSS_OP_SQUARE_DIFF:
          *r = (x - y) * (x - y);
          break;
        case DATAMUNGE_NN_LOSS_OP_RELU:
          *r = fmax(x, 0);
          break;
        default:
          return datamunge_error(DATAMUNGE_LOGIC_ERROR, "test backend: unknown tensor primitive");
      }
    }
  }
  workspace->values[dest] = out;
  return DATAMUNGE_OK;
}

static void discard(void* user, size_t slot) {
  Workspace* workspace = user;
  ++workspace->discards;
  workspace->values[slot] = (Value){0};
}

static Value run(
    Workspace*             workspace,
    datamunge_nn_Loss      loss,
    datamunge_nn_Reduction reduction,
    double                 parameter,
    int64_t                axis) {
  const datamunge_nn_LossBackend backend = {workspace, shape, apply, discard};
  size_t                         slot    = DATAMUNGE_NN_LOSS_SLOTS;
  CHECK_OK(datamunge_nn_loss(loss, &backend, reduction, parameter, axis, &slot));
  CHECK(slot < DATAMUNGE_NN_LOSS_SLOTS);
  return slot < DATAMUNGE_NN_LOSS_SLOTS ? workspace->values[slot] : (Value){0};
}

int main(void) {
  Workspace w = {
      .values = {
          {.data = {1, 2, 3}, .dims = {3}, .rank = 1},
          {.data = {1, 0, 1}, .dims = {3}, .rank = 1}}};
  const datamunge_nn_Reduction none = DATAMUNGE_NN_REDUCTION_NONE;
  const datamunge_nn_Reduction sum  = DATAMUNGE_NN_REDUCTION_SUM;
  const datamunge_nn_Reduction mean = DATAMUNGE_NN_REDUCTION_MEAN;
  const Value                  mse  = run(&w, DATAMUNGE_NN_LOSS_MSE, none, 0, 0);
  CHECK(mse.rank == 1 && mse.data[0] == 0 && mse.data[1] == 4 && mse.data[2] == 4);
  CHECK_NEAR(run(&w, DATAMUNGE_NN_LOSS_MAE, mean, 0, 0).data[0], 4.0 / 3.0, 1e-15);
  CHECK_NEAR(run(&w, DATAMUNGE_NN_LOSS_HUBER_PAIR, sum, 1, 0).data[0], 3, 1e-15);
  CHECK_NEAR(run(&w, DATAMUNGE_NN_LOSS_HUBER, sum, 1, 0).data[2], 2.5, 1e-15);
  CHECK_NEAR(run(&w, DATAMUNGE_NN_LOSS_REDUCE, sum, 0, 0).data[0], 6, 1e-15);
  CHECK_NEAR(run(&w, DATAMUNGE_NN_LOSS_HINGE, sum, 0, 0).data[0], 1, 1e-15);

  const double z = log(exp(1) + exp(2) + exp(3));
  w.values[1]    = (Value){.data = {0, 1, 0}, .dims = {3}, .rank = 1};
  CHECK_NEAR(run(&w, DATAMUNGE_NN_LOSS_SOFTMAX, mean, 0, 0).data[0], z - 2, 1e-15);
  CHECK_NEAR(run(&w, DATAMUNGE_NN_LOSS_SOFTMAX, sum, .25, -1).data[0], z - 2, 1e-15);
  w.values[1] = (Value){.data = {2}};
  CHECK_NEAR(run(&w, DATAMUNGE_NN_LOSS_SPARSE, mean, 0, 0).data[0], z - 3, 1e-15);
  CHECK_NEAR(run(&w, DATAMUNGE_NN_LOSS_SPARSE, mean, .25, 0).data[0], z - 2.75, 1e-15);

  w.values[0]          = (Value){.data = {-1000, 0, 1000}, .dims = {3}, .rank = 1};
  w.values[1]          = (Value){.data = {0, 1, 1}, .dims = {3}, .rank = 1};
  const size_t before  = w.discards;
  const Value  sigmoid = run(&w, DATAMUNGE_NN_LOSS_SIGMOID, none, 0, 0);
  CHECK(w.discards == before + 5);
  CHECK(sigmoid.data[0] == 0 && sigmoid.data[2] == 0);
  CHECK_NEAR(sigmoid.data[1], log(2), 1e-15);

  w.values[0] = (Value){.data = {2}};
  w.values[1] = w.values[2] = w.values[3] = (Value){0};
  CHECK_NEAR(run(&w, DATAMUNGE_NN_LOSS_KL_GAUSSIAN, sum, 0, 0).data[0], 2, 1e-15);
  CHECK_NEAR(run(&w, DATAMUNGE_NN_LOSS_KL_STANDARD, mean, 0, 0).data[0], 2, 1e-15);

  const datamunge_nn_LossBackend backend = {&w, shape, apply, discard};
  size_t                         result  = 99;
  CHECK_OK(datamunge_nn_loss(DATAMUNGE_NN_LOSS_REDUCE, &backend, none, 0, 0, &result));
  CHECK(result == 0);
  result = 99;
  CHECK_STATUS(
      datamunge_nn_loss(DATAMUNGE_NN_LOSS_HUBER, &backend, none, 0, 0, &result),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "huber: delta must be positive");
  CHECK(result == 99);
  CHECK_STATUS(
      datamunge_nn_loss(DATAMUNGE_NN_LOSS_SPARSE, &backend, none, 0, 0, &result),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(
      datamunge_last_error(),
      "sparse_softmax_cross_entropy: labels [] must have one axis fewer than logits []");
  CHECK_STATUS(
      datamunge_nn_loss(DATAMUNGE_NN_LOSS_SOFTMAX, &backend, none, .1, 0, &result),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Tensor::size: axis 0 out of range for rank 0");

  w.calls   = 0;
  w.fail_on = 3;
  CHECK_STATUS(
      datamunge_nn_loss(DATAMUNGE_NN_LOSS_SIGMOID, &backend, mean, 0, 0, &result),
      DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "test backend failure");
  CHECK(w.calls == 3 && result == 99);
  return check_finish();
}
