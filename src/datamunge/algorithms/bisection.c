/** @file bisection.c
 *  @brief Shared finite-value bracket loop with optional chronological recording.
 */
#include <datamunge/algorithms/bisection.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>

typedef datamunge_algorithms_BisectionTrace bi_trace;
typedef datamunge_algorithms_BisectionStep bi_step;

/* std::midpoint for double, per the P0811R3 reference algorithm. */
static double bi_midpoint(double a, double b) {
  const double lo = DBL_MIN * 2, hi = DBL_MAX / 2;
  const double abs_a = a < 0 ? -a : a, abs_b = b < 0 ? -b : b;
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

const char* datamunge_algorithms_bisection_stop_name(datamunge_algorithms_BisectionStop stop) {
  switch (stop) {
    case DATAMUNGE_ALGORITHMS_BISECTION_NO_BRACKET: return "no bracket";
    case DATAMUNGE_ALGORITHMS_BISECTION_ENDPOINT: return "endpoint";
    case DATAMUNGE_ALGORITHMS_BISECTION_EXACT_VALUE: return "zero callback";
    case DATAMUNGE_ALGORITHMS_BISECTION_RESIDUAL: return "residual";
    case DATAMUNGE_ALGORITHMS_BISECTION_INTERVAL: return "interval";
    case DATAMUNGE_ALGORITHMS_BISECTION_STAGNATION: return "stagnation";
    case DATAMUNGE_ALGORITHMS_BISECTION_ITERATION_LIMIT: return "iteration limit";
  }
  return "unknown";
}

void datamunge_algorithms_BisectionTrace_free(bi_trace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  trace->steps = NULL;
  trace->step_count = 0;
}

static datamunge_status bi_evaluate(datamunge_algorithms_BisectionFunction f, void* ctx, double x, size_t* count,
                                    double* out) {
  ++*count;
  double value = 0;
  DATAMUNGE_TRY(f(ctx, x, &value));
  if (!isfinite(value))
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "bisection: callback returned a nonfinite value");
  *out = value;
  return DATAMUNGE_OK;
}

static datamunge_algorithms_RootResult bi_root(bool converged, double root, int iterations, double residual) {
  datamunge_algorithms_RootResult r = {converged, root, iterations, residual};
  return r;
}

static datamunge_status bi_run(datamunge_algorithms_BisectionFunction f, void* ctx, double a, double b,
                               datamunge_algorithms_BisectionOptions options, int record, bi_trace* trace,
                               size_t* cap) {
  if (!f || !isfinite(a) || !isfinite(b) || !isfinite(options.x_tolerance) || options.x_tolerance <= 0 ||
      !isfinite(options.residual_tolerance) || options.residual_tolerance < 0 || options.max_iterations <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "bisection: finite endpoints and valid positive position/budget required");
  if (a > b) {
    const double t = a;
    a = b;
    b = t;
  }
  trace->lower = a;
  trace->upper = b;
  double fa = 0, fb = 0;
  DATAMUNGE_TRY(bi_evaluate(f, ctx, a, &trace->evaluations, &fa));
  if (fa == 0) {
    trace->result = bi_root(true, a, 0, 0);
    trace->stop = DATAMUNGE_ALGORITHMS_BISECTION_ENDPOINT;
    trace->lower = trace->upper = a;
    trace->radius = 0;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(bi_evaluate(f, ctx, b, &trace->evaluations, &fb));
  if (fb == 0) {
    trace->result = bi_root(true, b, 0, 0);
    trace->stop = DATAMUNGE_ALGORITHMS_BISECTION_ENDPOINT;
    trace->lower = trace->upper = b;
    trace->radius = 0;
    return DATAMUNGE_OK;
  }
  if (!signbit(fa) == !signbit(fb)) return DATAMUNGE_OK;
  for (int iteration = 1;; ++iteration) {
    const double c = bi_midpoint(a, b);
    double fc = 0;
    DATAMUNGE_TRY(bi_evaluate(f, ctx, c, &trace->evaluations, &fc));
    const double left = c - a, right = b - c;
    const double radius = left < right ? right : left;
    trace->result = bi_root(false, c, iteration, fabs(fc));
    trace->lower = a;
    trace->upper = b;
    trace->radius = radius;
    if (record) {
      if (trace->step_count == *cap) {
        const size_t next = *cap ? *cap * 2 : 16;
        bi_step* p = (bi_step*)datamunge_realloc(trace->steps, next * sizeof *p);
        if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "bisection_trace: out of memory");
        trace->steps = p;
        *cap = next;
      }
      bi_step s = {a, b, fa, fb, c, fc, radius};
      trace->steps[trace->step_count++] = s;
    }
    if (fc == 0) {
      trace->stop = DATAMUNGE_ALGORITHMS_BISECTION_EXACT_VALUE;
      trace->result.converged = true;
      return DATAMUNGE_OK;
    }
    if (options.residual_tolerance > 0 && fabs(fc) < options.residual_tolerance) {
      trace->stop = DATAMUNGE_ALGORITHMS_BISECTION_RESIDUAL;
      trace->result.converged = true;
      return DATAMUNGE_OK;
    }
    if (radius < options.x_tolerance) {
      trace->stop = DATAMUNGE_ALGORITHMS_BISECTION_INTERVAL;
      trace->result.converged = true;
      return DATAMUNGE_OK;
    }
    if (c == a || c == b) {
      trace->stop = DATAMUNGE_ALGORITHMS_BISECTION_STAGNATION;
      return DATAMUNGE_OK;
    }
    if (iteration == options.max_iterations) {
      trace->stop = DATAMUNGE_ALGORITHMS_BISECTION_ITERATION_LIMIT;
      return DATAMUNGE_OK;
    }
    if (!signbit(fc) == !signbit(fa)) {
      a = c;
      fa = fc;
    } else {
      b = c;
      fb = fc;
    }
  }
}

datamunge_status datamunge_algorithms_bisection_trace(datamunge_algorithms_BisectionFunction f, void* context,
                                                      double a, double b,
                                                      datamunge_algorithms_BisectionOptions options, int record,
                                                      bi_trace* out) {
  bi_trace t;
  t.result = datamunge_algorithms_RootResult_default();
  t.stop = DATAMUNGE_ALGORITHMS_BISECTION_NO_BRACKET;
  t.steps = NULL;
  t.step_count = 0;
  t.evaluations = 0;
  t.lower = 0;
  t.upper = 0;
  t.radius = INFINITY;
  size_t cap = 0;
  const datamunge_status st = bi_run(f, context, a, b, options, record, &t, &cap);
  if (st != DATAMUNGE_OK) {
    datamunge_free(t.steps);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_bisection(datamunge_algorithms_BisectionFunction f, void* context, double a,
                                                double b, double tol, int max_iter,
                                                datamunge_algorithms_RootResult* out) {
  datamunge_algorithms_BisectionOptions o = {tol, tol, max_iter};
  bi_trace t;
  DATAMUNGE_TRY(datamunge_algorithms_bisection_trace(f, context, a, b, o, 0, &t));
  *out = t.result;
  return DATAMUNGE_OK;
}
