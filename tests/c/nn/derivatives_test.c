#include <datamunge/base/alloc.h>
#include <datamunge/nn/derivatives.h>

#include "../check.h"

/** @brief Roles in the small analytic tensor backend used to test the C orchestration. */
enum Role { INPUT, LEAF, VALUE, SEED, SEED_LEAF, FIRST_GRADIENT, INNER };

/** @brief A small scalar, vector, or matrix that can carry a differentiable role. */
typedef struct Tensor {
  double    data[4];
  int64_t   axes[2];
  int64_t   size;
  size_t    rank;
  enum Role role;
  bool      tracked;
} Tensor;

/** @brief Backend instrumentation and choice of vector or scalar test function. */
typedef struct State {
  int  live;
  int  evaluations;
  int  backward_passes;
  int  retained;
  int  calls;
  int  fail_at;
  bool scalar;
  bool constant;
} State;

/** @brief Create one tracked ownership reference, or fail before publishing it. */
static datamunge_status own(State* state, Tensor t, void** out) {
  if (state->calls++ == state->fail_at)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "injected derivative callback failure");
  Tensor* result = datamunge_alloc(sizeof(*result));
  if (!result)
    return DATAMUNGE_NO_MEMORY;
  *result = t;
  ++state->live;
  *out = result;
  return DATAMUNGE_OK;
}

static void release(void* user, void* value) {
  --((State*)user)->live;
  datamunge_free(value);
}

static datamunge_status leaf(void* user, void* x, void** out) {
  Tensor t  = *(const Tensor*)x;
  t.tracked = true;
  t.role    = LEAF;
  return own(user, t, out);
}

static datamunge_status eval(void* user, void* x, void** out) {
  State*        state = user;
  const Tensor* t     = x;
  CHECK(t->role == LEAF && t->tracked);
  ++state->evaluations;
  Tensor value   = {.axes = {2}, .size = 2, .rank = 1, .role = VALUE, .tracked = !state->constant};
  const double a = t->data[0], b = t->data[1];
  if (state->scalar) {
    value.axes[0] = 1;
    value.size    = 1;
    value.data[0] = a * a + 3 * a * b + 2 * b * b;
  } else {
    value.data[0] = a * a;
    value.data[1] = a * b;
  }
  return own(user, value, out);
}

static datamunge_status shape(void* user, void* x, datamunge_nn_DerivativeShape* out) {
  (void)user;
  const Tensor* t = x;
  *out            = (datamunge_nn_DerivativeShape){t->axes, t->rank};
  return DATAMUNGE_OK;
}

static datamunge_status count(void* user, void* x, int64_t* out) {
  (void)user;
  *out = ((const Tensor*)x)->size;
  return DATAMUNGE_OK;
}

static datamunge_status tracked(void* user, void* x, bool* out) {
  (void)user;
  *out = ((const Tensor*)x)->tracked;
  return DATAMUNGE_OK;
}

static datamunge_status detach(void* user, void* x, void** out) {
  Tensor t  = *(const Tensor*)x;
  t.tracked = false;
  return own(user, t, out);
}

static datamunge_status zeros(void* user, void* x, datamunge_nn_DerivativeZeros kind, void** out) {
  Tensor t = *(const Tensor*)x;
  memset(t.data, 0, sizeof(t.data));
  t.tracked = kind == DATAMUNGE_NN_DERIVATIVE_ZERO_LEAF;
  if (t.tracked)
    t.role = SEED_LEAF;
  if (kind == DATAMUNGE_NN_DERIVATIVE_FLAT_ZEROS) {
    t.rank    = 1;
    t.axes[0] = t.size;
  }
  return own(user, t, out);
}

static datamunge_status reshape(void* user, void* x, const int64_t* axes, size_t rank, void** out) {
  CHECK(rank <= 2);
  Tensor t = *(const Tensor*)x;
  t.rank   = rank;
  for (size_t i = 0; i < rank; ++i)
    t.axes[i] = axes[i];
  return own(user, t, out);
}

static datamunge_status basis(void* user, void* x, int64_t index, void** out) {
  Tensor t  = *(const Tensor*)x;
  t.role    = SEED;
  t.tracked = false;
  CHECK_OK(datamunge_nn_derivative_seed(DATAMUNGE_NN_FLOAT64, t.size, index, t.data));
  return own(user, t, out);
}

static datamunge_status
gradient(void* user, void* y, void* x, void* seed, bool create, bool retain, void** out) {
  State*        state = user;
  const Tensor* value = y;
  Tensor        g     = *(const Tensor*)x;
  ++state->backward_passes;
  state->retained += retain;
  g.tracked = create;
  g.role    = FIRST_GRADIENT;
  if (value->role == VALUE) {
    if (state->scalar) {
      CHECK(!seed && create);
      g.data[0] = 2 * g.data[0] + 3 * g.data[1];
      g.data[1] = 3 * ((const Tensor*)x)->data[0] + 4 * g.data[1];
    } else {
      CHECK(seed != NULL);
      const Tensor* cotangent = seed;
      g.data[0]               = 2 * g.data[0] * cotangent->data[0] + g.data[1] * cotangent->data[1];
      g.data[1]               = ((const Tensor*)x)->data[0] * cotangent->data[1];
    }
  } else if (value->role == INNER || value->role == FIRST_GRADIENT) {
    const Tensor* direction = value->role == INNER ? value : seed;
    const double  a = direction->data[0], b = direction->data[1];
    if (state->scalar) {
      g.data[0] = 2 * a + 3 * b;
      g.data[1] = 3 * a + 4 * b;
    } else {
      CHECK(value->role == INNER && ((const Tensor*)x)->role == SEED_LEAF);
      g.data[0] = 4 * a;
      g.data[1] = 3 * a + 2 * b;
    }
  } else {
    *out = NULL;
    return DATAMUNGE_OK;
  }
  return own(state, g, out);
}

static datamunge_status inner(void* user, void* a, void* b, void** out) {
  const Tensor* g = a;
  Tensor        t = *(const Tensor*)b;
  CHECK(g->role == FIRST_GRADIENT || !g->tracked);
  CHECK(!t.tracked);
  t.role    = INNER;
  t.rank    = 0;
  t.size    = 1;
  t.tracked = g->tracked;
  return own(user, t, out);
}

static datamunge_status
stack(void* user, const datamunge_nn_DerivativeValue* rows, size_t n, void** out) {
  CHECK(n == 1 || n == 2);
  Tensor t = {.axes = {(int64_t)n, 2}, .rank = 2, .size = (int64_t)(2 * n)};
  for (size_t i = 0; i < n; ++i) {
    const Tensor* row = rows[i];
    CHECK(row->rank == 1 && row->axes[0] == 2);
    memcpy(t.data + 2 * i, row->data, 2 * sizeof(double));
  }
  return own(user, t, out);
}

/** @brief Connect the analytic backend to the same entry points used by the C++ facade. */
static datamunge_nn_DerivativeBackend backend(State* state) {
  return (datamunge_nn_DerivativeBackend){state,
                                          leaf,
                                          eval,
                                          shape,
                                          count,
                                          tracked,
                                          detach,
                                          zeros,
                                          reshape,
                                          basis,
                                          gradient,
                                          inner,
                                          stack,
                                          release};
}

int main(void) {
  Tensor       x             = {.data = {2, 3}, .axes = {2}, .size = 2, .rank = 1};
  Tensor       v             = {.data = {1, -2}, .axes = {2}, .size = 2, .rank = 1};
  Tensor       u             = {.data = {-1, 3}, .axes = {2}, .size = 2, .rank = 1};
  const double expected[][4] = {{-2, -4}, {-4, 3}, {4, 0, 3, 2}, {2, 3, 3, 4}, {7, 9}};
  for (datamunge_nn_DerivativeKind kind = DATAMUNGE_NN_VJP; kind <= DATAMUNGE_NN_HVP; ++kind) {
    State state = {.fail_at = -1, .scalar = kind >= DATAMUNGE_NN_HESSIAN};
    const datamunge_nn_DerivativeBackend ops    = backend(&state);
    void*                                result = NULL;
    CHECK_OK(datamunge_nn_derivative(kind, &ops, &x, kind == DATAMUNGE_NN_VJP ? &v : &u, &result));
    const Tensor* t         = result;
    const bool    is_matrix = kind == DATAMUNGE_NN_JACOBIAN || kind == DATAMUNGE_NN_HESSIAN;
    CHECK(t->size == (is_matrix ? 4 : 2));
    CHECK(!memcmp(t->data, expected[kind], (size_t)t->size * sizeof(double)));
    CHECK(state.evaluations == (kind == DATAMUNGE_NN_HESSIAN ? 2 : 1));
    CHECK(state.retained == (is_matrix ? 2 : 0));
    CHECK(
        state.backward_passes == (kind == DATAMUNGE_NN_HESSIAN ? 3
                                  : kind == DATAMUNGE_NN_VJP   ? 1
                                                               : 2));
    CHECK(state.live == 1 && !x.tracked);
    release(&state, result);
    CHECK(state.live == 0);

    const int calls = state.calls;
    for (int failure = 0; failure < calls; ++failure) {
      state  = (State){.fail_at = failure, .scalar = kind >= DATAMUNGE_NN_HESSIAN};
      result = NULL;
      CHECK_STATUS(datamunge_nn_derivative(kind, &ops, &x, &u, &result), DATAMUNGE_RUNTIME_ERROR);
      CHECK_STR(datamunge_last_error(), "injected derivative callback failure");
      CHECK(!result && !state.live);
    }
  }
  State                                state  = {.fail_at = -1, .constant = true};
  const datamunge_nn_DerivativeBackend ops    = backend(&state);
  void*                                result = NULL;
  CHECK_OK(datamunge_nn_derivative(DATAMUNGE_NN_JACOBIAN, &ops, &x, NULL, &result));
  CHECK(((const Tensor*)result)->size == 4 && ((const Tensor*)result)->data[3] == 0);
  CHECK(!state.backward_passes);
  release(&state, result);
  CHECK_STATUS(
      datamunge_nn_derivative(DATAMUNGE_NN_HESSIAN, &ops, &x, NULL, &result),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hessian: f must return one element");
  CHECK(!state.live);
  u.axes[0] = 1;
  CHECK_STATUS(
      datamunge_nn_derivative(DATAMUNGE_NN_JVP, &ops, &x, &u, &result), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "jvp: shape mismatch");

  int64_t seed[3] = {7, 8, 9};
  CHECK_OK(datamunge_nn_derivative_seed(DATAMUNGE_NN_INT64, 3, 1, seed));
  CHECK(seed[0] == 0 && seed[1] == 1 && seed[2] == 0);
  CHECK_STATUS(
      datamunge_nn_derivative_seed(DATAMUNGE_NN_INT64, 3, 3, seed), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
