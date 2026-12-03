/** @file itp.c
 *  @brief One shared finite-value ITP loop with exact-call histories and independent stopping.
 */
#include <datamunge/algorithms/itp.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_ItpStep itp_step;
typedef datamunge_algorithms_ItpOptions itp_options;

typedef struct itp_sink {
  itp_step* data;
  size_t size, cap;
} itp_sink;

const char* datamunge_algorithms_itp_stop_name(datamunge_algorithms_ItpStop stop) {
  switch (stop) {
    case DATAMUNGE_ALGORITHMS_ITP_NO_BRACKET: return "no bracket";
    case DATAMUNGE_ALGORITHMS_ITP_ENDPOINT: return "endpoint";
    case DATAMUNGE_ALGORITHMS_ITP_EXACT_VALUE: return "zero callback";
    case DATAMUNGE_ALGORITHMS_ITP_RESIDUAL: return "residual";
    case DATAMUNGE_ALGORITHMS_ITP_INTERVAL: return "interval";
    case DATAMUNGE_ALGORITHMS_ITP_ITERATION_LIMIT: return "iteration limit";
    case DATAMUNGE_ALGORITHMS_ITP_PROJECTION_LIMIT: return "projection limit";
    case DATAMUNGE_ALGORITHMS_ITP_STAGNATION: return "stagnation";
  }
  return "unknown";
}

void datamunge_algorithms_ItpTrace_free(datamunge_algorithms_ItpTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  trace->steps = NULL;
  trace->step_count = 0;
}

/* std::midpoint for double, per the P0811R3 reference algorithm. */
static double itp_midpoint(double a, double b) {
  const double lo = DBL_MIN * 2, hi = DBL_MAX / 2;
  const double abs_a = a < 0 ? -a : a, abs_b = b < 0 ? -b : b;
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief std::clamp(v, lo, hi) as min(max(v, lo), hi). */
static long double itp_clamp(long double v, long double lo, long double hi) {
  const long double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

#define ITP_FINITE(dst, expr)                                                                              \
  do {                                                                                                     \
    const long double itp_v_ = (expr);                                                                     \
    if (!isfinite(itp_v_)) return datamunge_error(DATAMUNGE_OVERFLOW, "ITP working arithmetic");           \
    (dst) = itp_v_;                                                                                        \
  } while (0)

static datamunge_status itp_evaluate(datamunge_algorithms_ItpFunction f, void* ctx, double x, size_t* evaluations,
                                     double* out) {
  if (*evaluations == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ITP callback count");
  ++*evaluations;
  double value = 0;
  DATAMUNGE_TRY(f(ctx, x, &value));
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "ITP finite callback required");
  *out = value;
  return DATAMUNGE_OK;
}

static datamunge_status itp_radius(double a, double b, double x, long double* out) {
  const long double l = (long double)x - a, r = (long double)b - x;
  ITP_FINITE(*out, l < r ? r : l);
  return DATAMUNGE_OK;
}

static long double itp_projection_radius(double epsilon, int exponent, long double half) {
  int e = 0;
  frexpl((long double)epsilon, &e);
  if ((long long)e + exponent > LDBL_MAX_EXP) return half;
  const long double budget = ldexpl((long double)epsilon, exponent);
  return itp_clamp(budget - half, 0.L, half);
}

static datamunge_status itp_admit(const itp_sink* sink, const itp_options* o) {
  if (sink && ((o->max_records && sink->size >= o->max_records) ||
               sink->size == (size_t)PTRDIFF_MAX / sizeof(itp_step)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ITP actual candidate record cap");
  return DATAMUNGE_OK;
}

static datamunge_status itp_push(itp_sink* sink, const itp_step* s) {
  if (!sink) return DATAMUNGE_OK;
  if (sink->size == sink->cap) {
    const size_t next = sink->cap ? sink->cap * 2 : 16;
    itp_step* p = (itp_step*)datamunge_realloc(sink->data, next * sizeof *p);
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "itp_trace: out of memory");
    sink->data = p;
    sink->cap = next;
  }
  sink->data[sink->size++] = *s;
  return DATAMUNGE_OK;
}

static datamunge_algorithms_RootResult itp_root(bool converged, double root, int iterations, double residual) {
  datamunge_algorithms_RootResult r = {converged, root, iterations, residual};
  return r;
}

static datamunge_status itp_execute(datamunge_algorithms_ItpFunction f, void* ctx, double a, double b, itp_options o,
                                    itp_sink* capture, datamunge_algorithms_ItpRun* res) {
  if (!f || !isfinite(a) || !isfinite(b) || !isfinite(o.x_tolerance) || o.x_tolerance <= 0 ||
      !isfinite(o.residual_tolerance) || o.residual_tolerance < 0 || o.max_iterations < 0 || o.extra_iterations < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ITP finite endpoints/valid controls required");
  if (a > b) {
    const double t = a;
    a = b;
    b = t;
  }
  long double initial_width = 0;
  ITP_FINITE(initial_width, (long double)b - a);
  datamunge_algorithms_ItpRun r;
  memset(&r, 0, sizeof r);
  r.result = datamunge_algorithms_RootResult_default();
  r.stop = DATAMUNGE_ALGORITHMS_ITP_NO_BRACKET;
  r.radius = (long double)INFINITY;
  r.lower = a;
  r.upper = b;
  long double half = initial_width / 2;
  while (half > o.x_tolerance) {
    half /= 2;
    ++r.bisection_bound;
  }
  if (o.extra_iterations > INT_MAX - r.bisection_bound)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ITP projection exponent");
  r.projection_bound = r.bisection_bound + o.extra_iterations;
  double fa = 0, fb = 0;
  DATAMUNGE_TRY(itp_evaluate(f, ctx, a, &r.evaluations, &fa));
  if (fa == 0) {
    r.result = itp_root(true, a, 0, 0);
    r.stop = DATAMUNGE_ALGORITHMS_ITP_ENDPOINT;
    r.lower = r.upper = a;
    r.radius = 0;
    *res = r;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(itp_evaluate(f, ctx, b, &r.evaluations, &fb));
  if (fb == 0) {
    r.result = itp_root(true, b, 0, 0);
    r.stop = DATAMUNGE_ALGORITHMS_ITP_ENDPOINT;
    r.lower = r.upper = b;
    r.radius = 0;
    *res = r;
    return DATAMUNGE_OK;
  }
  if (!signbit(fa) == !signbit(fb)) {
    *res = r;
    return DATAMUNGE_OK;
  }
  int completed = 0;
  for (;;) {
    const double midpoint = itp_midpoint(a, b);
    long double mid_radius = 0;
    DATAMUNGE_TRY(itp_radius(a, b, midpoint, &mid_radius));
    datamunge_algorithms_ItpStop final_reason = DATAMUNGE_ALGORITHMS_ITP_NO_BRACKET;
    if (mid_radius <= o.x_tolerance) final_reason = DATAMUNGE_ALGORITHMS_ITP_INTERVAL;
    else if (midpoint == a || midpoint == b) final_reason = DATAMUNGE_ALGORITHMS_ITP_STAGNATION;
    else if (completed >= o.max_iterations) final_reason = DATAMUNGE_ALGORITHMS_ITP_ITERATION_LIMIT;
    else if (completed >= r.projection_bound) final_reason = DATAMUNGE_ALGORITHMS_ITP_PROJECTION_LIMIT;
    if (final_reason != DATAMUNGE_ALGORITHMS_ITP_NO_BRACKET) {
      DATAMUNGE_TRY(itp_admit(capture, &o));
      double fm = 0;
      DATAMUNGE_TRY(itp_evaluate(f, ctx, midpoint, &r.evaluations, &fm));
      r.result = itp_root(final_reason == DATAMUNGE_ALGORITHMS_ITP_INTERVAL, midpoint, completed, fabs(fm));
      r.stop = final_reason;
      r.lower = a;
      r.upper = b;
      r.radius = mid_radius;
      if (fm == 0) {
        r.result.converged = true;
        r.stop = DATAMUNGE_ALGORITHMS_ITP_EXACT_VALUE;
        r.lower = r.upper = midpoint;
        r.radius = 0;
      } else if (o.residual_tolerance > 0 && fabs(fm) < o.residual_tolerance) {
        r.result.converged = true;
        r.stop = DATAMUNGE_ALGORITHMS_ITP_RESIDUAL;
      }
      if (capture) {
        itp_step s = {completed, false, a, b, fa, fb, 0, 0, 0, 0, 0, midpoint, fm, mid_radius, false};
        DATAMUNGE_TRY(itp_push(capture, &s));
      }
      *res = r;
      return DATAMUNGE_OK;
    }
    long double width = 0, centre = 0, xf = 0, delta = 0, xt = 0, wide_x = 0;
    ITP_FINITE(width, (long double)b - a);
    ITP_FINITE(centre, (long double)a + width / 2);
    const long double wa = fabsl((long double)fa), wb = fabsl((long double)fb);
    /* Scale callback magnitudes first, avoiding both a cross-product and wa+wb overflow. */
    const long double scale = wa < wb ? wb : wa;
    const long double weight = (wa / scale) / (wa / scale + wb / scale);
    ITP_FINITE(xf, (long double)a + width * weight);
    /* Algebraically kappa1*width^2, with kappa1=.2/initial_width; avoids squaring. */
    ITP_FINITE(delta, .2L * width * (width / initial_width));
    const int sigma = (centre > xf) - (centre < xf);
    if (fabsl(centre - xf) > delta) ITP_FINITE(xt, xf + sigma * delta);
    else xt = centre;
    const long double rp = itp_projection_radius(o.x_tolerance, r.projection_bound - completed, width / 2);
    ITP_FINITE(wide_x, itp_clamp(xt, centre - rp, centre + rp));
    double x = (double)wide_x;
    bool adjusted = false;
    if (!(a < x && x < b)) {
      x = midpoint;
      adjusted = true;
    }
    adjusted = adjusted || fabsl((long double)x - centre) > rp;
    DATAMUNGE_TRY(itp_admit(capture, &o));
    double fx = 0;
    DATAMUNGE_TRY(itp_evaluate(f, ctx, x, &r.evaluations, &fx));
    ++completed;
    long double xr = 0;
    DATAMUNGE_TRY(itp_radius(a, b, x, &xr));
    if (capture) {
      itp_step s = {completed, true, a, b, fa, fb, centre, xf, delta, xt, rp, x, fx, xr, adjusted};
      DATAMUNGE_TRY(itp_push(capture, &s));
    }
    r.result = itp_root(false, x, completed, fabs(fx));
    r.lower = a;
    r.upper = b;
    r.radius = xr;
    if (fx == 0) {
      r.result.converged = true;
      r.stop = DATAMUNGE_ALGORITHMS_ITP_EXACT_VALUE;
      r.lower = r.upper = x;
      r.radius = 0;
      *res = r;
      return DATAMUNGE_OK;
    }
    if (o.residual_tolerance > 0 && fabs(fx) < o.residual_tolerance) {
      r.result.converged = true;
      r.stop = DATAMUNGE_ALGORITHMS_ITP_RESIDUAL;
      *res = r;
      return DATAMUNGE_OK;
    }
    if (!signbit(fx) == !signbit(fa)) {
      a = x;
      fa = fx;
    } else {
      b = x;
      fb = fx;
    }
  }
}

datamunge_status datamunge_algorithms_itp_run(datamunge_algorithms_ItpFunction f, void* context, double a, double b,
                                              itp_options options, datamunge_algorithms_ItpRun* out) {
  return itp_execute(f, context, a, b, options, NULL, out);
}

datamunge_status datamunge_algorithms_itp_trace(datamunge_algorithms_ItpFunction f, void* context, double a, double b,
                                                itp_options options, datamunge_algorithms_ItpTrace* out) {
  itp_sink sink = {NULL, 0, 0};
  datamunge_algorithms_ItpRun run;
  const datamunge_status st = itp_execute(f, context, a, b, options, &sink, &run);
  if (st != DATAMUNGE_OK) {
    datamunge_free(sink.data);
    return st;
  }
  out->run = run;
  out->steps = sink.data;
  out->step_count = sink.size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_itp(datamunge_algorithms_ItpFunction f, void* context, double a, double b,
                                          double tol, int max_iter, datamunge_algorithms_RootResult* out) {
  const itp_options o = {tol, tol, max_iter, 1, 0};
  datamunge_algorithms_ItpRun run;
  DATAMUNGE_TRY(itp_execute(f, context, a, b, o, NULL, &run));
  *out = run.result;
  return DATAMUNGE_OK;
}
