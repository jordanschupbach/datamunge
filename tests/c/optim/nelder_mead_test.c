/* C tests for optim/nelder_mead (downhill simplex). */
#include <datamunge/optim/nelder_mead.h>

#include "../check.h"

/** Rosenbrock in 2-D, or a shifted sphere in any dimension, with call counting and a failure. */
typedef struct Obj {
  int rosenbrock;
  int fail_after;
  int calls;
} Obj;

static datamunge_status obj(void* self, const double* x, size_t n, double* value) {
  Obj* o = (Obj*)self;
  double v = 0.0;
  size_t i;
  if (o->fail_after >= 0 && o->calls >= o->fail_after) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "boom");
  ++o->calls;
  if (o->rosenbrock) {
    v = 100.0 * (x[1] - x[0] * x[0]) * (x[1] - x[0] * x[0]) + (1.0 - x[0]) * (1.0 - x[0]);
  } else {
    for (i = 0; i < n; ++i) v += (x[i] - (double)i) * (x[i] - (double)i);
  }
  *value = v;
  return DATAMUNGE_OK;
}

int main(void) {
  Obj state = {1, -1, 0};
  datamunge_optim_ArbitraryFunction f = {&state, obj};
  datamunge_optim_NelderMeadOptions o = datamunge_optim_NelderMeadOptions_default();
  double x[2] = {-1.2, 1.0};
  double value = -1.0;

  /* Rosenbrock from the classic start. */
  o.max_iterations = 5000;
  o.tolerance = 1e-14;
  CHECK_OK(datamunge_optim_NelderMead_optimize(&o, &f, x, 2, &value));
  CHECK_NEAR(x[0], 1.0, 1e-4);
  CHECK_NEAR(x[1], 1.0, 1e-4);
  CHECK(value < 1e-8);

  /* A 20-dimensional sphere (more than 16 vertices: the merge-sort ranking path). */
  {
    double y[20] = {0};
    size_t i;
    int close = 1;
    state.rosenbrock = 0;
    o.max_iterations = 200000;
    CHECK_OK(datamunge_optim_NelderMead_optimize(&o, &f, y, 20, &value));
    for (i = 0; i < 20; ++i)
      if (fabs(y[i] - (double)i) > 1e-2) close = 0;
    CHECK(close);
    CHECK(value < 1e-3);
    state.rosenbrock = 1;
  }

  /* Zero iterations: the start and its value. */
  {
    datamunge_optim_NelderMeadOptions z = o;
    double y[2] = {1.0, 1.0};
    z.max_iterations = 0;
    CHECK_OK(datamunge_optim_NelderMead_optimize(&z, &f, y, 2, &value));
    CHECK(y[0] == 1.0 && y[1] == 1.0 && value == 0.0);
  }

  /* Validation, with the C++ messages. */
  {
    const struct {
      int field;
      double v;
      const char* msg;
    } cases[] = {
        {0, 0.0, "NelderMead: initial_simplex_scale must be positive"},
        {1, 0.0, "NelderMead: reflection must be positive"},
        {2, 1.0, "NelderMead: expansion must be greater than 1"},
        {3, 1.0, "NelderMead: contraction must be in (0, 1)"},
        {4, 0.0, "NelderMead: shrink must be in (0, 1)"},
        {5, -1.0, "NelderMead: tolerance must be non-negative"},
    };
    size_t c;
    for (c = 0; c < sizeof cases / sizeof cases[0]; ++c) {
      datamunge_optim_NelderMeadOptions bad = o;
      double* fields[] = {&bad.initial_simplex_scale, &bad.reflection, &bad.expansion,
                          &bad.contraction, &bad.shrink, &bad.tolerance};
      *fields[cases[c].field] = cases[c].v;
      CHECK_STATUS(datamunge_optim_NelderMead_optimize(&bad, &f, x, 2, &value), DATAMUNGE_INVALID_ARGUMENT);
      CHECK_STR(datamunge_last_error(), cases[c].msg);
    }
  }

  /* Callback failures propagate unchanged. */
  state.fail_after = 2;
  state.calls = 0;
  CHECK_STATUS(datamunge_optim_NelderMead_optimize(&o, &f, x, 2, &value), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "boom");
  CHECK(state.calls == 2);

  return check_finish();
}
