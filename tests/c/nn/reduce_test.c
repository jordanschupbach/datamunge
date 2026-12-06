/** @file reduce_test.c
 *  @brief CPU reduction layout, dtype rules, empty axes, normalization and scans. */
#include <datamunge/nn/reduce.h>

#include "../check.h"

typedef struct ScalarBackend {
  double values[DATAMUNGE_NN_REDUCE_SLOTS];
  size_t calls, fail_at, guarded, keeps, discarded;
  bool   active[DATAMUNGE_NN_REDUCE_SLOTS];
} ScalarBackend;

/* Reductions over a scalar are identities. Track which slots the backend can read. */
static datamunge_status apply_scalar(void* user, size_t slot, datamunge_nn_ReduceStep op) {
  ScalarBackend* s = user;
  if (++s->calls == s->fail_at)
    return DATAMUNGE_DOMAIN_ERROR;
  CHECK(slot < DATAMUNGE_NN_REDUCE_SLOTS && !s->active[slot]);
  CHECK(s->active[op.a] && s->active[op.b] && s->active[op.c]);
  s->guarded += op.no_grad;
  s->keeps += op.keepdims;
  const double a = s->values[op.a], b = s->values[op.b], c = s->values[op.c];
  double       result = a;
  switch (op.op) {
    case DATAMUNGE_NN_REDUCE_OP_FLOAT:
    case DATAMUNGE_NN_REDUCE_OP_SUM:
    case DATAMUNGE_NN_REDUCE_OP_MEAN:
    case DATAMUNGE_NN_REDUCE_OP_MAX:
    case DATAMUNGE_NN_REDUCE_OP_PRODUCT:
    case DATAMUNGE_NN_REDUCE_OP_DETACH:
    case DATAMUNGE_NN_REDUCE_OP_CAST_INT64:
    case DATAMUNGE_NN_REDUCE_OP_CAST_LIKE:
    case DATAMUNGE_NN_REDUCE_OP_RESHAPE:
    case DATAMUNGE_NN_REDUCE_OP_BROADCAST:
    case DATAMUNGE_NN_REDUCE_OP_SQUEEZE:
      break;
    case DATAMUNGE_NN_REDUCE_OP_COUNT_DIV:
      result = a / op.number;
      break;
    case DATAMUNGE_NN_REDUCE_OP_ADD:
      result = a + b;
      break;
    case DATAMUNGE_NN_REDUCE_OP_SUB:
      result = a - b;
      break;
    case DATAMUNGE_NN_REDUCE_OP_MUL:
      result = a * b;
      break;
    case DATAMUNGE_NN_REDUCE_OP_DIV:
      result = a / b;
      break;
    case DATAMUNGE_NN_REDUCE_OP_SQUARE:
      result = a * a;
      break;
    case DATAMUNGE_NN_REDUCE_OP_SQRT:
      result = sqrt(a);
      break;
    case DATAMUNGE_NN_REDUCE_OP_EXP:
      result = exp(a);
      break;
    case DATAMUNGE_NN_REDUCE_OP_LOG:
      result = log(a);
      break;
    case DATAMUNGE_NN_REDUCE_OP_IS_FINITE:
      result = isfinite(a);
      break;
    case DATAMUNGE_NN_REDUCE_OP_EQUAL:
      result = a == b;
      break;
    case DATAMUNGE_NN_REDUCE_OP_EQUAL_SCALAR:
      result = a == op.number;
      break;
    case DATAMUNGE_NN_REDUCE_OP_WHERE_ELSE:
      result = a != 0 ? b : op.number;
      break;
    case DATAMUNGE_NN_REDUCE_OP_WHERE_THEN:
      result = a != 0 ? op.number : b;
      break;
    case DATAMUNGE_NN_REDUCE_OP_WHERE:
      result = a != 0 ? b : c;
      break;
  }
  s->active[slot] = true;
  s->values[slot] = result;
  return DATAMUNGE_OK;
}

static void discard_scalar(void* user, size_t slot) {
  ScalarBackend* s = user;
  CHECK(s->active[slot]);
  s->active[slot] = false;
  ++s->discarded;
}

static void test_formulas(void) {
  const struct {
    datamunge_nn_ReduceFormula kind;
    double                     a, b, c, result;
    size_t                     guarded;
    bool                       keepdims;
  } cases[] = {
      {DATAMUNGE_NN_REDUCE_MEAN, 6, 0, 0, 2, 0, true},
      {DATAMUNGE_NN_REDUCE_VARIANCE, 6, 0, 0, 0, 0, false},
      {DATAMUNGE_NN_REDUCE_STD_DEV, 6, 0, 0, 0, 0, true},
      {DATAMUNGE_NN_REDUCE_NORM, -6, 0, 0, 6, 0, true},
      {DATAMUNGE_NN_REDUCE_LOGSUMEXP, 1000, 0, 0, 1000, 3, false},
      {DATAMUNGE_NN_REDUCE_LOGSUMEXP, -INFINITY, 0, 0, -INFINITY, 3, true},
      {DATAMUNGE_NN_REDUCE_SOFTMAX, 1000, 0, 0, 1, 0, false},
      {DATAMUNGE_NN_REDUCE_LOGSOFTMAX, 1000, 0, 0, 0, 0, false},
      {DATAMUNGE_NN_REDUCE_SOFTMAX_VJP, 3, 1, 0, 0, 0, false},
      {DATAMUNGE_NN_REDUCE_LOGSOFTMAX_VJP, 3, 0, 0, 0, 0, false},
      {DATAMUNGE_NN_REDUCE_EXTREMUM_VJP, -4, -4, 8, 8, 0, false},
      {DATAMUNGE_NN_REDUCE_PRODUCT_VJP, -4, -4, 8, 8, 2, false},
      {DATAMUNGE_NN_REDUCE_PRODUCT_VJP, 0, 0, 8, 8, 2, false},
  };
  for (size_t i = 0; i < sizeof cases / sizeof cases[0]; ++i) {
    ScalarBackend s = {
        .values = {cases[i].a, cases[i].b, cases[i].c}, .active = {true, true, true}};
    const datamunge_nn_ReduceBackend backend = {&s, apply_scalar, discard_scalar};
    size_t                           result  = 0;
    CHECK_OK(datamunge_nn_reduce_formula(cases[i].kind, &backend, cases[i].keepdims, 3, &result));
    CHECK(s.active[result] && s.values[result] == cases[i].result);
    CHECK(s.guarded == cases[i].guarded);
    if (cases[i].kind == DATAMUNGE_NN_REDUCE_MEAN)
      CHECK(s.keeps == 1);
    if (cases[i].kind == DATAMUNGE_NN_REDUCE_LOGSUMEXP)
      CHECK(s.discarded == 3);
  }
  ScalarBackend                    s       = {.fail_at = 3, .active = {true, true, true}};
  const datamunge_nn_ReduceBackend backend = {&s, apply_scalar, NULL};
  size_t                           result  = SIZE_MAX;
  CHECK_STATUS(
      datamunge_nn_reduce_formula(DATAMUNGE_NN_REDUCE_NORM, &backend, false, 0, &result),
      DATAMUNGE_DOMAIN_ERROR);
  CHECK(s.calls == 3 && result == SIZE_MAX);
  CHECK_STATUS(
      datamunge_nn_reduce_formula((datamunge_nn_ReduceFormula)255, &backend, false, 0, &result),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(s.calls == 3 && result == SIZE_MAX);
}

static void test_axis_helpers(void) {
  int64_t axes[3], inverse[3], elements = -1;
  CHECK_OK(datamunge_nn_reduce_axes(3, NULL, 0, "mean", axes));
  CHECK(axes[0] == 0 && axes[1] == 1 && axes[2] == 2);
  CHECK_OK(datamunge_nn_reduce_axes(3, (int64_t[]){-1, 0}, 2, "mean", axes));
  CHECK(axes[0] == 0 && axes[1] == 2);
  CHECK_OK(datamunge_nn_reduce_axes(0, NULL, 0, "mean", NULL));
  CHECK_STATUS(
      datamunge_nn_reduce_axes(3, (int64_t[]){-1, 2}, 2, "mean", axes), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mean: repeated axis");
  CHECK_STATUS(
      datamunge_nn_reduce_axes(3, (int64_t[]){-1, 2, -4}, 3, "mean", axes),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mean: axis -4 out of range for rank 3");
  CHECK_OK(datamunge_nn_reduce_axis_last(3, 0, axes, inverse));
  CHECK(axes[0] == 1 && axes[1] == 2 && axes[2] == 0);
  CHECK(inverse[0] == 2 && inverse[1] == 0 && inverse[2] == 1);
  CHECK_STATUS(datamunge_nn_reduce_axis_last(3, 3, axes, inverse), DATAMUNGE_INVALID_ARGUMENT);
  const int64_t pair[] = {0, 1};
  CHECK_OK(datamunge_nn_reduce_elements((int64_t[]){2, 3}, 2, pair, 2, NULL, &elements));
  CHECK(elements == 6);
  CHECK_STATUS(
      datamunge_nn_reduce_elements((int64_t[]){INT64_MAX, 2}, 2, pair, 2, NULL, &elements),
      DATAMUNGE_OVERFLOW);
  CHECK(elements == 6);
  CHECK_OK(datamunge_nn_reduce_elements((int64_t[]){2, 0}, 2, pair, 2, NULL, &elements));
  CHECK(elements == 0);
  CHECK_STATUS(
      datamunge_nn_reduce_elements((int64_t[]){2, 0}, 2, pair, 2, "Max", &elements),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Max: empty axis");
}

int main(void) {
  test_axis_helpers();
  test_formulas();
  const int64_t           shape[] = {2, 3, 4}, strides[] = {12, 4, 1}, axes[] = {0, 2};
  int64_t                 perm[3], steps[3], keep[3];
  datamunge_nn_ReducePlan plan;
  CHECK_OK(datamunge_nn_reduce_plan(shape, strides, 3, axes, 2, perm, steps, keep, &plan));
  CHECK(plan.rows == 3 && plan.width == 8 && plan.kept == 1 && !plan.leading && !plan.trailing);
  CHECK(
      perm[0] == 3 && perm[1] == 2 && perm[2] == 4 && steps[0] == 4 && steps[1] == 12 &&
      steps[2] == 1);
  CHECK(keep[0] == 1 && keep[1] == 3 && keep[2] == 1);
  CHECK_OK(datamunge_nn_reduce_plan(NULL, NULL, 0, NULL, 0, NULL, NULL, NULL, &plan));
  CHECK(plan.rows == 1 && plan.width == 1 && !plan.leading && plan.trailing);
  CHECK_STATUS(
      datamunge_nn_reduce_plan(shape, strides, 3, (int64_t[]){1, 1}, 2, perm, steps, keep, &plan),
      DATAMUNGE_INVALID_ARGUMENT);

  const float data[] = {16777216.f, 2, 1, 4, -16777216.f, 0};
  float       f[6];
  CHECK_OK(datamunge_nn_reduce_packed(data, f, DATAMUNGE_NN_FLOAT32, 2, 3, true, DATAMUNGE_NN_SUM));
  CHECK(f[0] == 1 && f[1] == 6);
  CHECK_OK(
      datamunge_nn_reduce_packed(data, f, DATAMUNGE_NN_FLOAT32, 2, 3, false, DATAMUNGE_NN_PRODUCT));
  CHECK(f[0] == 33554432.0f && f[1] == 0);
  CHECK_OK(
      datamunge_nn_reduce_packed(NULL, f, DATAMUNGE_NN_FLOAT32, 2, 0, false, DATAMUNGE_NN_SUM));
  CHECK(f[0] == 0 && f[1] == 0);
  CHECK_OK(
      datamunge_nn_reduce_packed(NULL, f, DATAMUNGE_NN_FLOAT32, 2, 0, true, DATAMUNGE_NN_PRODUCT));
  CHECK(f[0] == 1 && f[1] == 1);
  CHECK_STATUS(
      datamunge_nn_reduce_packed(
          data, f, DATAMUNGE_NN_FLOAT32, 2, INT64_MAX, false, DATAMUNGE_NN_SUM),
      DATAMUNGE_OVERFLOW);

  const int64_t integers[] = {
      INT64_C(9007199254740993), INT64_C(9007199254740992), INT64_C(9007199254740993)};
  int64_t counts[6];
  CHECK_OK(datamunge_nn_arg_reduce_packed(integers, counts, DATAMUNGE_NN_INT64, 1, 3, true));
  CHECK(counts[0] == 0);
  CHECK_OK(datamunge_nn_arg_reduce_packed(integers, counts, DATAMUNGE_NN_INT64, 1, 3, false));
  CHECK(counts[0] == 1);
  const double exceptional[] = {-0.0, 0.0, NAN, -9, NAN, 4};
  double       d[6];
  CHECK_OK(datamunge_nn_reduce_packed(
      exceptional, d, DATAMUNGE_NN_FLOAT64, 2, 3, false, DATAMUNGE_NN_MAXIMUM));
  CHECK(isnan(d[0]) && isnan(d[1]));
  CHECK_OK(datamunge_nn_arg_reduce_packed(exceptional, counts, DATAMUNGE_NN_FLOAT64, 2, 3, false));
  CHECK(counts[0] == 2 && counts[1] == 1);
  CHECK_OK(datamunge_nn_reduce_packed(
      exceptional, counts, DATAMUNGE_NN_FLOAT64, 2, 3, false, DATAMUNGE_NN_COUNT_NONZERO));
  CHECK(counts[0] == 1 && counts[1] == 3);
  uint8_t logical[2];
  CHECK_OK(datamunge_nn_reduce_packed(
      exceptional, logical, DATAMUNGE_NN_FLOAT64, 2, 3, false, DATAMUNGE_NN_ALL));
  CHECK(logical[0] == 0 && logical[1] == 1);
  CHECK_OK(
      datamunge_nn_reduce_packed(NULL, logical, DATAMUNGE_NN_BOOL, 2, 0, true, DATAMUNGE_NN_ALL));
  CHECK(logical[0] == 1 && logical[1] == 1);
  CHECK_OK(
      datamunge_nn_reduce_packed(NULL, logical, DATAMUNGE_NN_BOOL, 2, 0, true, DATAMUNGE_NN_ANY));
  CHECK(logical[0] == 0 && logical[1] == 0);

  const int32_t sequence[] = {1, 2, 3, 4, 5, 6};
  int32_t       scan[6];
  CHECK_OK(
      datamunge_nn_cumsum_packed(sequence, scan, DATAMUNGE_NN_INT32, 2, 3, false, false, false));
  CHECK(scan[0] == 1 && scan[2] == 6 && scan[3] == 4 && scan[5] == 15);
  CHECK_OK(datamunge_nn_cumsum_packed(sequence, scan, DATAMUNGE_NN_INT32, 2, 3, false, true, true));
  CHECK(scan[0] == 5 && scan[2] == 0 && scan[3] == 11 && scan[5] == 0);
  CHECK_OK(datamunge_nn_cumsum_packed(
      (uint8_t[]){0, 1, 1}, counts, DATAMUNGE_NN_BOOL, 1, 3, false, false, true));
  CHECK(counts[0] == 2 && counts[1] == 2 && counts[2] == 1);
  CHECK_OK(
      datamunge_nn_cumsum_packed(sequence, scan, DATAMUNGE_NN_INT32, 2, 3, true, false, false));
  CHECK(
      scan[0] == 1 && scan[1] == 2 && scan[2] == 4 && scan[3] == 6 && scan[4] == 9 &&
      scan[5] == 12);
  CHECK_OK(datamunge_nn_cumsum_packed(sequence, scan, DATAMUNGE_NN_INT32, 2, 3, true, true, true));
  CHECK(
      scan[0] == 8 && scan[1] == 10 && scan[2] == 5 && scan[3] == 6 && scan[4] == 0 &&
      scan[5] == 0);

  const double values[] = {1000, 1000, 1000, -INFINITY, -INFINITY, -INFINITY};
  CHECK_OK(datamunge_nn_softmax_packed(values, d, DATAMUNGE_NN_FLOAT64, 2, 3, false));
  CHECK(d[0] == 1.0 / 3 && d[1] == d[0] && d[2] == d[0] && isnan(d[3]) && isnan(d[5]));
  CHECK_OK(datamunge_nn_softmax_packed(values, d, DATAMUNGE_NN_FLOAT64, 2, 3, true));
  CHECK(d[0] == -log(3.0) && d[1] == d[0] && isnan(d[3]));
  const float probabilities[] = {0.25f, 0.5f, 0.25f}, seed[] = {4.f, 0.f, -2.f};
  CHECK_OK(datamunge_nn_softmax_vjp_packed(seed, probabilities, f, DATAMUNGE_NN_FLOAT32, 1, 3));
  CHECK(f[0] == 0.875f && f[1] == -0.25f && f[2] == -0.625f);
  return check_finish();
}
