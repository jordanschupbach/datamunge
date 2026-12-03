/** @file moead_examples.c
 *  @brief ZDT1 benchmark helpers and the original MOEA/D illustration (C port of moead_examples.cpp).
 */
#include <datamunge/optim/moead_examples.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

datamunge_status datamunge_optim_ZDT1Objective_init(datamunge_optim_ZDT1Objective* f, size_t variables) {
  if (variables < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ZDT1Objective: at least two variables required");
  memset(f, 0, sizeof *f);
  f->variables = variables;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_ZDT1Objective_evaluate(const datamunge_optim_ZDT1Objective* f, const double* x,
                                                        size_t n, double out[2]) {
  if (n != f->variables) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ZDT1Objective: invalid dimension");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(x[i]) || x[i] < 0 || x[i] > 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ZDT1Objective: finite unit bounds required");
  double sum = 0;
  for (size_t i = 1; i < n; ++i) sum += x[i];
  const double g = 1 + 9 * sum / (double)(n - 1);
  out[0] = x[0];
  out[1] = g * (1 - sqrt(x[0] / g));
  return DATAMUNGE_OK;
}

static datamunge_status zdt1_callback(void* self, const double* x, size_t n, const double** out, size_t* size) {
  datamunge_optim_ZDT1Objective* f = (datamunge_optim_ZDT1Objective*)self;
  DATAMUNGE_TRY(datamunge_optim_ZDT1Objective_evaluate(f, x, n, f->objectives));
  *out = f->objectives;
  *size = 2;
  return DATAMUNGE_OK;
}

datamunge_optim_MultiObjectiveFunction datamunge_optim_ZDT1Objective_function(datamunge_optim_ZDT1Objective* f) {
  datamunge_optim_MultiObjectiveFunction t;
  t.self = f;
  t.evaluate = zdt1_callback;
  return t;
}

datamunge_status datamunge_optim_zdt1_front_summary(const double* const* objectives, const size_t* sizes, size_t count,
                                                    datamunge_optim_ZDT1FrontSummary* out) {
  if (!count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zdt1_front_summary: nonempty front required");
  datamunge_optim_ZDT1FrontSummary s;
  s.points = count;
  s.min_f1 = INFINITY;
  s.max_f1 = -s.min_f1;
  s.max_gap = -s.min_f1;
  s.mean_gap = 0;
  long double total = 0;
  for (size_t i = 0; i < count; ++i) {
    const double* f = objectives[i];
    if (sizes[i] != 2 || !isfinite(f[0]) || !isfinite(f[1]) || f[0] < 0 || f[0] > 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zdt1_front_summary: invalid objectives");
    s.min_f1 = f[0] < s.min_f1 ? f[0] : s.min_f1;
    s.max_f1 = s.max_f1 < f[0] ? f[0] : s.max_f1;
    const double gap = f[1] - (1 - sqrt(f[0]));
    total += gap;
    s.max_gap = s.max_gap < gap ? gap : s.max_gap;
  }
  s.mean_gap = (double)(total / count);
  *out = s;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_zdt1_front(size_t n, double** out) {
  *out = NULL;
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zdt1_front: at least two points required");
  if (n > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "zdt1_front: point cap exceeded");
  double* p = (double*)datamunge_alloc(2 * n * sizeof(double));
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  for (size_t i = 0; i < n; ++i) {
    const double x = (double)i / (double)(n - 1);
    p[2 * i] = x;
    p[2 * i + 1] = 1 - sqrt(x);
  }
  *out = p;
  return DATAMUNGE_OK;
}

static double score(const double w[2], const double f[2]) {
  double value = 0;
  for (int k = 0; k < 2; ++k) {
    const double wk = w[k] < 1e-6 ? 1e-6 : w[k];
    const double term = wk * fabs(f[k]);
    value = value < term ? term : value;
  }
  return value;
}

void datamunge_optim_moead_original_choices(datamunge_optim_MOEADDiscreteChoice* out) {
  static const double candidates[5][2] = {{0, 1}, {.25, .5}, {.5, .293}, {.75, .134}, {1, 0}};
  static const double weights[5][2] = {{1, 0}, {.7, .3}, {.5, .5}, {.3, .7}, {0, 1}};
  for (int j = 0; j < 5; ++j) {
    size_t best = 0;
    for (size_t i = 1; i < 5; ++i)
      if (score(weights[j], candidates[i]) < score(weights[j], candidates[best])) best = i;
    out[j].weight[0] = weights[j][0];
    out[j].weight[1] = weights[j][1];
    out[j].objectives[0] = candidates[best][0];
    out[j].objectives[1] = candidates[best][1];
    out[j].score = score(weights[j], candidates[best]);
  }
}
