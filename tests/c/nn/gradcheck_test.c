#include <datamunge/nn/gradcheck.h>

#include "../check.h"

typedef struct State {
  double values[2];
  double output[2];
  double matrix[4];
  size_t begins, ends, samples, rows;
  size_t fail_sample;
  bool   short_sample, wrong, unused, constant;
  bool   probed, selected, cleared;
} State;

static datamunge_status tracked(void* user, size_t index, bool* out) {
  (void)user;
  *out = index == 0;
  return DATAMUNGE_OK;
}

static datamunge_status begin(
    void*                          user,
    datamunge_nn_JacobianKind      kind,
    size_t                         input,
    datamunge_nn_GradcheckProblem* out) {
  State* state = user;
  CHECK(input == 0);
  ++state->begins;
  *out = (datamunge_nn_GradcheckProblem){
      2, 2, kind == DATAMUNGE_NN_JACOBIAN_NUMERICAL ? state->values : NULL, !state->constant};
  return DATAMUNGE_OK;
}

static datamunge_status sample(void* user, datamunge_nn_GradcheckValues* out) {
  State* s = user;
  if (++s->samples == s->fail_sample)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "sample callback failure");
  const double a = s->values[0], b = s->values[1];
  s->output[0] = a * a + 2 * b;
  s->output[1] = -3 * a + b * b;
  *out         = (datamunge_nn_GradcheckValues){s->output, s->short_sample ? 1 : 2};
  return DATAMUNGE_OK;
}

static datamunge_status row(void* user, size_t index, datamunge_nn_GradcheckValues* out) {
  State* s = user;
  ++s->rows;
  if (s->unused && index == 1) {
    *out = (datamunge_nn_GradcheckValues){0};
    return DATAMUNGE_OK;
  }
  s->output[0] = index == 0 ? 2 * s->values[0] : -3;
  s->output[1] = index == 0 ? 2 : 2 * s->values[1];
  if (s->wrong && index == 0)
    s->output[1] += 2;
  *out = (datamunge_nn_GradcheckValues){s->output, 2};
  return DATAMUNGE_OK;
}

static void end(void* user) {
  State* s = user;
  ++s->ends;
  CHECK(s->values[0] == 1.5 && s->values[1] == -2.5);
}

static datamunge_status reserve(void* user, size_t rows, size_t cols, double** out) {
  State* s = user;
  CHECK(rows == 2 && cols == 2);
  *out = s->matrix;
  return DATAMUNGE_OK;
}

static datamunge_status probe(void* user, uint64_t seed) {
  State* s = user;
  CHECK(seed == 1234 && !s->probed);
  s->probed = true;
  return DATAMUNGE_OK;
}

static datamunge_status select_inputs(void* user, const size_t* ids, size_t count) {
  State* s = user;
  CHECK(s->probed && !s->selected && count == 1 && ids[0] == 0);
  s->selected = true;
  return DATAMUNGE_OK;
}

static void clear(void* user) {
  State* s = user;
  CHECK(s->selected);
  s->cleared = true;
}

typedef struct Projection {
  bool                       tracked, differentiated, joined;
  datamunge_nn_GradcheckPart parts[2];
} Projection;

static datamunge_status projection_output(void* user, bool* tracked_out) {
  *tracked_out = ((Projection*)user)->tracked;
  return DATAMUNGE_OK;
}

static datamunge_status differentiate(void* user) {
  ((Projection*)user)->differentiated = true;
  return DATAMUNGE_OK;
}

static bool defined(void* user, size_t part) {
  CHECK(((Projection*)user)->differentiated);
  return part == 0;
}

static datamunge_status append(void* user, size_t part, datamunge_nn_GradcheckPart kind) {
  ((Projection*)user)->parts[part] = kind;
  return DATAMUNGE_OK;
}

static datamunge_status join(void* user) {
  ((Projection*)user)->joined = true;
  return DATAMUNGE_OK;
}

int main(void) {
  State                               s = {.values = {1.5, -2.5}};
  const datamunge_nn_GradcheckBackend b = {&s, tracked, begin, sample, row, end};
  CHECK_OK(
      datamunge_nn_gradcheck_jacobian(&b, DATAMUNGE_NN_JACOBIAN_NUMERICAL, 0, 1e-4, reserve, &s));
  const double expected[] = {3, 2, -3, -5};
  for (size_t i = 0; i < 4; ++i)
    CHECK_NEAR(s.matrix[i], expected[i], 1e-10);
  CHECK(s.samples == 4 && s.begins == s.ends);
  CHECK_OK(
      datamunge_nn_gradcheck_jacobian(&b, DATAMUNGE_NN_JACOBIAN_ANALYTICAL, 0, 0, reserve, &s));
  for (size_t i = 0; i < 4; ++i)
    CHECK(s.matrix[i] == expected[i]);
  CHECK(s.rows == 2 && s.begins == s.ends);

  const datamunge_nn_GradcheckOptions options = {1e-4, 1e-8, 1e-8};
  datamunge_nn_GradcheckResult        result;
  CHECK_OK(datamunge_nn_gradcheck(&b, 2, options, &result));
  CHECK(result.ok && result.max_abs_error < 1e-10);
  s.wrong = true;
  CHECK_OK(datamunge_nn_gradcheck(&b, 2, options, &result));
  CHECK(!result.ok && result.input == 0 && result.entry == 1 && result.analytical == 4);
  CHECK_NEAR(result.numerical, 2, 1e-10);
  CHECK_NEAR(result.max_abs_error, 2, 1e-10);

  s.wrong  = false;
  s.unused = true;
  CHECK_OK(
      datamunge_nn_gradcheck_jacobian(&b, DATAMUNGE_NN_JACOBIAN_ANALYTICAL, 0, 0, reserve, &s));
  CHECK(s.matrix[0] == 3 && s.matrix[1] == 2 && s.matrix[2] == 0 && s.matrix[3] == 0);
  s.unused   = false;
  s.constant = true;
  CHECK_OK(
      datamunge_nn_gradcheck_jacobian(&b, DATAMUNGE_NN_JACOBIAN_ANALYTICAL, 0, 0, reserve, &s));
  CHECK(s.matrix[0] == 0 && s.matrix[1] == 0 && s.matrix[2] == 0 && s.matrix[3] == 0);
  s.constant = false;

  s.fail_sample = s.samples + 2;
  CHECK_STATUS(
      datamunge_nn_gradcheck_jacobian(&b, DATAMUNGE_NN_JACOBIAN_NUMERICAL, 0, 1e-4, reserve, &s),
      DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "sample callback failure");
  CHECK(s.begins == s.ends);
  s.short_sample = true;
  CHECK_STATUS(
      datamunge_nn_gradcheck_jacobian(&b, DATAMUNGE_NN_JACOBIAN_NUMERICAL, 0, 1e-4, reserve, &s),
      DATAMUNGE_LENGTH_ERROR);
  s.short_sample = false;
  CHECK(s.begins == s.ends);

  const datamunge_nn_GradgradcheckBackend gg = {&b, probe, select_inputs, clear};
  CHECK_OK(datamunge_nn_gradgradcheck(&gg, 2, options, &result));
  CHECK(s.cleared && result.ok);
  Projection                             p         = {.tracked = true};
  const datamunge_nn_GradcheckProjection projected = {
      &p, projection_output, differentiate, defined, append, join};
  CHECK_OK(datamunge_nn_gradcheck_project(&projected, 2));
  CHECK(p.differentiated && p.joined);
  CHECK(
      p.parts[0] == DATAMUNGE_NN_GRADCHECK_GRADIENT &&
      p.parts[1] == DATAMUNGE_NN_GRADCHECK_MISSING);
  p = (Projection){0};
  CHECK_OK(datamunge_nn_gradcheck_project(&projected, 2));
  CHECK(
      !p.differentiated && p.joined && p.parts[0] == DATAMUNGE_NN_GRADCHECK_ZERO &&
      p.parts[1] == DATAMUNGE_NN_GRADCHECK_ZERO);
  return check_finish();
}
