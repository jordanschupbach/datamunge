#include <datamunge/nn/gradient_tricks.h>

#include "../check.h"

typedef struct Value {
  double  number;
  int64_t extent;
} Value;

typedef struct State {
  Value    values[DATAMUNGE_NN_GRADIENT_SLOTS];
  size_t   calls;
  size_t   fail_at;
  size_t   draws;
  unsigned live;
} State;

static datamunge_status shape(void* user, size_t slot, const int64_t** dims, size_t* rank) {
  const State* s = user;
  CHECK((s->live & (1u << slot)) != 0);
  *dims = &s->values[slot].extent;
  *rank = 1;
  return DATAMUNGE_OK;
}

static datamunge_status apply(void* user, const datamunge_nn_GradientStep* step) {
  State* s = user;
  if (++s->calls == s->fail_at)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "test backend error");
  CHECK(step->dest >= 2 && step->dest < DATAMUNGE_NN_GRADIENT_SLOTS);
  CHECK(step->first < step->dest && step->second < step->dest);
  CHECK((s->live & (1u << step->first)) != 0);
  CHECK((s->live & (1u << step->second)) != 0);
  const Value a = s->values[step->first], b = s->values[step->second];
  Value       out = a;
  switch (step->op) {
    case DATAMUNGE_NN_GRAD_OP_STOP:
    case DATAMUNGE_NN_GRAD_OP_DETACH:
    case DATAMUNGE_NN_GRAD_OP_CLONE:
    case DATAMUNGE_NN_GRAD_OP_CAST_LIKE:
      break;
    case DATAMUNGE_NN_GRAD_OP_FLOOR:
      out.number = floor(a.number);
      break;
    case DATAMUNGE_NN_GRAD_OP_ROUND:
      out.number = nearbyint(a.number);
      break;
    case DATAMUNGE_NN_GRAD_OP_UNIFORM:
      ++s->draws;
      out.number = 0.25;
      break;
    case DATAMUNGE_NN_GRAD_OP_LESS:
      out.number = a.number < b.number;
      break;
    case DATAMUNGE_NN_GRAD_OP_ADD:
      out.number = a.number + b.number;
      break;
    case DATAMUNGE_NN_GRAD_OP_SUBTRACT:
      out.number = a.number - b.number;
      break;
    case DATAMUNGE_NN_GRAD_OP_MULTIPLY:
      out.number = a.number * b.number;
      break;
    case DATAMUNGE_NN_GRAD_OP_DIVIDE:
      out.number = a.number / step->low;
      break;
    case DATAMUNGE_NN_GRAD_OP_MULTIPLY_BY:
      out.number = a.number * step->low;
      break;
    case DATAMUNGE_NN_GRAD_OP_CLIP:
      out.number = fmin(fmax(a.number, step->low), step->high);
      break;
    case DATAMUNGE_NN_GRAD_OP_GE:
      out.number = a.number >= step->low;
      break;
    case DATAMUNGE_NN_GRAD_OP_LE:
      out.number = a.number <= step->low;
      break;
  }
  s->values[step->dest] = out;
  s->live |= 1u << step->dest;
  return DATAMUNGE_OK;
}

static void discard(void* user, size_t slot) {
  State* s = user;
  CHECK(slot >= 2 && (s->live & (1u << slot)) != 0);
  s->live &= ~(1u << slot);
}

static double run(State* s, const datamunge_nn_GradientPlan* plan, bool backward) {
  s->live                                    = 3;
  const datamunge_nn_GradientBackend backend = {s, shape, apply, discard};
  size_t                             result  = DATAMUNGE_NN_GRADIENT_SLOTS;
  CHECK_OK(datamunge_nn_gradient_run(plan, backward, &backend, &result));
  CHECK(result < DATAMUNGE_NN_GRADIENT_SLOTS);
  return result < DATAMUNGE_NN_GRADIENT_SLOTS ? s->values[result].number : NAN;
}

int main(void) {
  State                              s       = {.values = {{1.3, 1}, {5, 1}}};
  const datamunge_nn_GradientBackend backend = {&s, shape, apply, discard};
  const datamunge_nn_GradientOptions none    = {0};
  datamunge_nn_GradientPlan          plan;
  CHECK_OK(datamunge_nn_gradient_plan(DATAMUNGE_NN_GRAD_STRAIGHT, none, &plan));
  CHECK(!plan.name);
  CHECK_NEAR(run(&s, &plan, false), 5, 1e-15);
  size_t result      = 99;
  s.values[1].extent = 2;
  CHECK_STATUS(
      datamunge_nn_gradient_run(&plan, false, &backend, &result), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "straight_through: shape mismatch");
  CHECK(result == 99);
  CHECK_STATUS(
      datamunge_nn_gradient_run(&plan, true, &backend, &result), DATAMUNGE_INVALID_ARGUMENT);
  s.values[1].extent = 1;

  CHECK_OK(datamunge_nn_gradient_plan(DATAMUNGE_NN_GRAD_STOCHASTIC, none, &plan));
  CHECK(!plan.name);
  CHECK_NEAR(run(&s, &plan, false), 2, 1e-15);
  s.values[0].number = 1.1;
  CHECK_NEAR(run(&s, &plan, false), 1, 1e-15);
  CHECK(s.draws == 2);

  CHECK_OK(datamunge_nn_gradient_plan(DATAMUNGE_NN_GRAD_ROUND, none, &plan));
  CHECK_STR(plan.name, "RoundSTE");
  s.values[0].number = 2.5;
  CHECK_NEAR(run(&s, &plan, false), 2, 1e-15);
  CHECK_NEAR(run(&s, &plan, true), 5, 1e-15);
  CHECK_STATUS(
      datamunge_nn_gradient_plan(DATAMUNGE_NN_GRAD_QUANTIZE, none, &plan),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fake_quantize: step must be positive");
  const datamunge_nn_GradientOptions quant = {.scale = 0.25, .qmin = -4, .qmax = 4};
  CHECK_OK(datamunge_nn_gradient_plan(DATAMUNGE_NN_GRAD_QUANTIZE, quant, &plan));
  CHECK_STR(plan.name, "FakeQuantize");
  CHECK(plan.low == -1 && plan.high == 1);
  CHECK_NEAR(run(&s, &plan, false), 1, 1e-15);
  CHECK_NEAR(run(&s, &plan, true), 0, 1e-15);
  s.values[0].number = -1;
  CHECK_NEAR(run(&s, &plan, true), 5, 1e-15);
  s.values[0].number = 1;
  CHECK_NEAR(run(&s, &plan, true), 5, 1e-15);

  const datamunge_nn_GradientOptions scale = {.scale = 3};
  CHECK_OK(datamunge_nn_gradient_plan(DATAMUNGE_NN_GRAD_REVERSE, scale, &plan));
  CHECK_STR(plan.name, "GradientReversal");
  CHECK_NEAR(run(&s, &plan, false), 1, 1e-15);
  CHECK_NEAR(run(&s, &plan, true), -15, 1e-15);
  CHECK_OK(datamunge_nn_gradient_plan(DATAMUNGE_NN_GRAD_SCALE, scale, &plan));
  CHECK_STR(plan.name, "ScaleGradient");
  CHECK_NEAR(run(&s, &plan, true), 15, 1e-15);
  const datamunge_nn_GradientOptions clip = {.low = -1, .high = 3};
  CHECK_OK(datamunge_nn_gradient_plan(DATAMUNGE_NN_GRAD_CLIP, clip, &plan));
  CHECK_STR(plan.name, "ClipGradient");
  CHECK_NEAR(run(&s, &plan, false), 1, 1e-15);
  CHECK_NEAR(run(&s, &plan, true), 3, 1e-15);

  CHECK_OK(datamunge_nn_gradient_plan(DATAMUNGE_NN_GRAD_STOCHASTIC, none, &plan));
  s.calls   = 0;
  s.fail_at = 2;
  CHECK_STATUS(datamunge_nn_gradient_run(&plan, false, &backend, &result), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "test backend error");
  CHECK(s.calls == 2 && s.draws == 2 && result == 99);
  return check_finish();
}
