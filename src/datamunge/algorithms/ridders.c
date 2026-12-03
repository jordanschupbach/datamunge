/** @file ridders.c
 *  @brief One finite callback stream with normalized interpolation and bracket updates. */
#include <datamunge/algorithms/ridders.h>

#include <datamunge/base/alloc.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* std::midpoint for double, per the P0811R3 reference algorithm. */
static double rid_midpoint(double a, double b) {
  const double lo = DBL_MIN * 2, hi = DBL_MAX / 2;
  const double abs_a = a < 0 ? -a : a, abs_b = b < 0 ? -b : b;
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/* Whether both values are negative or both nonnegative. */
static int rid_same(double a, double b) { return (a < 0) == (b < 0); }

datamunge_algorithms_RiddersOptions datamunge_algorithms_RiddersOptions_default(void) {
  datamunge_algorithms_RiddersOptions o;
  o.max_iterations = 100;
  o.residual_tolerance = 1e-10;
  o.x_tolerance = 1e-10;
  o.max_evaluations = 1000000;
  o.max_trace_entries = 1000000;
  return o;
}

void datamunge_algorithms_RiddersRun_free(datamunge_algorithms_RiddersRun* run) {
  if (!run) return;
  datamunge_free(run->evaluations);
  datamunge_free(run->steps);
  run->evaluations = NULL;
  run->evaluation_count = 0;
  run->steps = NULL;
  run->step_count = 0;
}

typedef struct rid_state {
  datamunge_algorithms_RiddersFunction f;
  void* context;
  const datamunge_algorithms_RiddersOptions* o;
  int capture;
  size_t retained;
  size_t evaluation_cap;
  size_t step_cap;
  datamunge_algorithms_RiddersRun* out;
} rid_state;

static datamunge_status rid_admit(rid_state* s) {
  if (!s->capture) return DATAMUNGE_OK;
  if (s->retained == SIZE_MAX || (s->o->max_trace_entries && s->retained >= s->o->max_trace_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Ridders: history policy");
  ++s->retained;
  return DATAMUNGE_OK;
}

static datamunge_status rid_evaluate(rid_state* s, double x, double* value) {
  datamunge_algorithms_RiddersRun* out = s->out;
  if (out->function_evaluations == SIZE_MAX ||
      (s->o->max_evaluations && out->function_evaluations >= s->o->max_evaluations))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Ridders: callback policy");
  DATAMUNGE_TRY(rid_admit(s));
  ++out->function_evaluations;
  double v = 0;
  DATAMUNGE_TRY(s->f(s->context, x, &v));
  if (!isfinite(v)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Ridders: nonfinite callback");
  if (s->capture) {
    if (out->evaluation_count == s->evaluation_cap) {
      const size_t cap = s->evaluation_cap ? s->evaluation_cap * 2 : 16;
      datamunge_algorithms_RiddersEvaluation* grown =
          (datamunge_algorithms_RiddersEvaluation*)datamunge_realloc(out->evaluations, cap * sizeof *grown);
      if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "Ridders: out of memory");
      out->evaluations = grown;
      s->evaluation_cap = cap;
    }
    out->evaluations[out->evaluation_count].x = x;
    out->evaluations[out->evaluation_count].value = v;
    ++out->evaluation_count;
  }
  *value = v;
  return DATAMUNGE_OK;
}

static datamunge_status rid_push_step(rid_state* s, const datamunge_algorithms_RiddersStep* step) {
  datamunge_algorithms_RiddersRun* out = s->out;
  if (out->step_count == s->step_cap) {
    const size_t cap = s->step_cap ? s->step_cap * 2 : 16;
    datamunge_algorithms_RiddersStep* grown =
        (datamunge_algorithms_RiddersStep*)datamunge_realloc(out->steps, cap * sizeof *grown);
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "Ridders: out of memory");
    out->steps = grown;
    s->step_cap = cap;
  }
  out->steps[out->step_count++] = *step;
  return DATAMUNGE_OK;
}

static datamunge_status rid_solve(rid_state* s, double a, double b) {
  const datamunge_algorithms_RiddersOptions* o = s->o;
  datamunge_algorithms_RiddersRun* out = s->out;
  double fa = 0, fb = 0;
  DATAMUNGE_TRY(rid_evaluate(s, a, &fa));
  DATAMUNGE_TRY(rid_evaluate(s, b, &fb));
  out->result.root = fabs(fa) <= fabs(fb) ? a : b;
  out->result.residual = fabs(fb) < fabs(fa) ? fabs(fb) : fabs(fa);
  datamunge_algorithms_RiddersStop stop = DATAMUNGE_ALGORITHMS_RIDDERS_BUDGET;
  if (fa == 0 || fb == 0) {
    out->bracketed = true;
    stop = DATAMUNGE_ALGORITHMS_RIDDERS_RESIDUAL;
    goto finish;
  }
  if (rid_same(fa, fb)) {
    stop = DATAMUNGE_ALGORITHMS_RIDDERS_NO_BRACKET;
    goto finish;
  }
  out->bracketed = true;
  if (o->residual_tolerance > 0 && out->result.residual <= o->residual_tolerance) {
    stop = DATAMUNGE_ALGORITHMS_RIDDERS_RESIDUAL;
    goto finish;
  }
  if (o->x_tolerance > 0 && (long double)b - a <= o->x_tolerance) {
    stop = DATAMUNGE_ALGORITHMS_RIDDERS_INTERVAL;
    goto finish;
  }
  for (size_t iteration = 0; iteration < o->max_iterations; ++iteration) {
    const double mid = rid_midpoint(a, b);
    if (mid == a || mid == b) {
      stop = DATAMUNGE_ALGORITHMS_RIDDERS_STAGNATION;
      goto finish;
    }
    DATAMUNGE_TRY(rid_admit(s));
    datamunge_algorithms_RiddersStep event;
    memset(&event, 0, sizeof event);
    event.a = a;
    event.b = b;
    event.fa = fa;
    event.fb = fb;
    event.midpoint = mid;
    double fm = 0;
    DATAMUNGE_TRY(rid_evaluate(s, mid, &fm));
    event.midpoint_value = fm;
    double candidate = mid, value = fm;
    int residual = fm == 0 || (o->residual_tolerance > 0 && fabs(fm) <= o->residual_tolerance);
    if (!residual) {
      const long double la = fabsl((long double)fa), lb = fabsl((long double)fb), lm = fabsl((long double)fm);
      long double scale = la;
      if (scale < lb) scale = lb;
      if (scale < lm) scale = lm;
      const long double sa = fa / scale, sb = fb / scale, sm = fm / scale, radicand = sm * sm - sa * sb;
      event.normalized_radicand = radicand;
      const long double corrected =
          (long double)mid + ((long double)mid - a) * (fa >= fb ? 1.L : -1.L) * sm / sqrtl(radicand);
      candidate = (double)corrected;
      if (!isfinite(candidate) || !(candidate > a && candidate < b)) {
        candidate = mid;
        event.safeguarded = true;
      }
      if (candidate != mid) {
        DATAMUNGE_TRY(rid_evaluate(s, candidate, &value));
        event.correction_evaluated = true;
      }
      residual = value == 0 || (o->residual_tolerance > 0 && fabs(value) <= o->residual_tolerance);
    }
    event.candidate = candidate;
    event.candidate_value = value;
    out->result.root = candidate;
    out->result.residual = fabs(value);
    ++out->result.iterations;
    if (!residual) {
      if (!rid_same(fm, value)) {
        a = mid;
        fa = fm;
        b = candidate;
        fb = value;
      } else if (!rid_same(fa, value)) {
        b = candidate;
        fb = value;
      } else {
        a = candidate;
        fa = value;
      }
      if (b < a) {
        double t = a;
        a = b;
        b = t;
        t = fa;
        fa = fb;
        fb = t;
      }
    }
    event.a_after = a;
    event.b_after = b;
    if (s->capture) DATAMUNGE_TRY(rid_push_step(s, &event));
    if (residual) {
      stop = DATAMUNGE_ALGORITHMS_RIDDERS_RESIDUAL;
      goto finish;
    }
    if (o->x_tolerance > 0 && (long double)b - a <= o->x_tolerance) {
      stop = DATAMUNGE_ALGORITHMS_RIDDERS_INTERVAL;
      goto finish;
    }
  }
  stop = DATAMUNGE_ALGORITHMS_RIDDERS_BUDGET;
finish:
  out->stop = stop;
  out->lower = a;
  out->upper = b;
  out->result.converged =
      stop == DATAMUNGE_ALGORITHMS_RIDDERS_RESIDUAL || stop == DATAMUNGE_ALGORITHMS_RIDDERS_INTERVAL;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_ridders_run(datamunge_algorithms_RiddersFunction f, void* context, double a,
                                                  double b, const datamunge_algorithms_RiddersOptions* options,
                                                  int capture, datamunge_algorithms_RiddersRun* out) {
  memset(out, 0, sizeof *out);
  out->stop = DATAMUNGE_ALGORITHMS_RIDDERS_NO_BRACKET;
  const datamunge_algorithms_RiddersOptions o = options ? *options : datamunge_algorithms_RiddersOptions_default();
  if (!f || !isfinite(a) || !isfinite(b) || !isfinite(o.residual_tolerance) || !isfinite(o.x_tolerance) ||
      o.residual_tolerance < 0 || o.x_tolerance < 0 || o.max_iterations > (size_t)INT_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Ridders: callback/endpoints/controls");
  if (b < a) {
    const double t = a;
    a = b;
    b = t;
  }
  rid_state s = {f, context, &o, capture, 0, 0, 0, out};
  const datamunge_status st = rid_solve(&s, a, b);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_RiddersRun_free(out);
    memset(out, 0, sizeof *out);
  }
  return st;
}

datamunge_status datamunge_algorithms_ridders(datamunge_algorithms_RiddersFunction f, void* context, double a,
                                              double b, double tol, int max_iter,
                                              datamunge_algorithms_RootResult* out) {
  memset(out, 0, sizeof *out);
  if (max_iter < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Ridders: negative budget");
  datamunge_algorithms_RiddersOptions o = datamunge_algorithms_RiddersOptions_default();
  o.max_iterations = (size_t)max_iter;
  o.residual_tolerance = tol;
  o.x_tolerance = tol;
  datamunge_algorithms_RiddersRun run;
  DATAMUNGE_TRY(datamunge_algorithms_ridders_run(f, context, a, b, &o, 0, &run));
  *out = run.result;
  datamunge_algorithms_RiddersRun_free(&run);
  return DATAMUNGE_OK;
}
