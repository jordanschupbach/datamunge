/** @file root_finding.c
 *  @brief Checked shared plain/Illinois false-position execution with optional evidence. */
#include <datamunge/algorithms/root_finding.h>

#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_FalsePositionOptions Options;
typedef datamunge_algorithms_FalsePositionOutcome Outcome;
typedef datamunge_algorithms_FalsePositionTrace Trace;
typedef datamunge_algorithms_FalsePositionStep Step;

datamunge_algorithms_FalsePositionOptions datamunge_algorithms_FalsePositionOptions_default(void) {
  Options o;
  o.policy = DATAMUNGE_ALGORITHMS_FALSE_POSITION_ILLINOIS;
  o.residual_tolerance = 1e-10;
  o.x_tolerance = 0;
  o.max_iterations = 200;
  return o;
}

const char* datamunge_algorithms_false_position_policy_name(datamunge_algorithms_FalsePositionPolicy policy) {
  switch (policy) {
    case DATAMUNGE_ALGORITHMS_FALSE_POSITION_PLAIN: return "plain";
    case DATAMUNGE_ALGORITHMS_FALSE_POSITION_ILLINOIS: return "illinois";
  }
  return "unknown";
}

const char* datamunge_algorithms_false_position_stop_name(datamunge_algorithms_FalsePositionStop stop) {
  switch (stop) {
    case DATAMUNGE_ALGORITHMS_FALSE_POSITION_NO_BRACKET: return "no bracket";
    case DATAMUNGE_ALGORITHMS_FALSE_POSITION_ENDPOINT: return "endpoint";
    case DATAMUNGE_ALGORITHMS_FALSE_POSITION_EXACT_VALUE: return "zero callback";
    case DATAMUNGE_ALGORITHMS_FALSE_POSITION_RESIDUAL: return "residual";
    case DATAMUNGE_ALGORITHMS_FALSE_POSITION_INTERVAL: return "interval";
    case DATAMUNGE_ALGORITHMS_FALSE_POSITION_STAGNATION: return "stagnation";
    case DATAMUNGE_ALGORITHMS_FALSE_POSITION_WEIGHT_UNDERFLOW: return "weight underflow";
    case DATAMUNGE_ALGORITHMS_FALSE_POSITION_ITERATION_LIMIT: return "iteration limit";
  }
  return "unknown";
}

/** @brief Negative/nonnegative sign agreement without multiplying. */
static int fp_same_sign(double x, double y) { return (x < 0.0) == (y < 0.0); }

/** @brief Capture state. */
typedef struct fp_capture {
  Trace* t;          /**< Trace, or NULL. */
  size_t limit;      /**< Quota (0 disables). */
  size_t eval_cap;   /**< Allocated evaluations. */
  size_t step_cap;   /**< Allocated steps. */
} fp_capture;

/** @brief Admits the next records and reserves their storage. */
static datamunge_status fp_admit(fp_capture* c, size_t evaluations, size_t steps) {
  Trace* t = c->t;
  if (!t) return DATAMUNGE_OK;
  if (evaluations > SIZE_MAX - steps) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "false-position capture count overflow");
  const size_t add = evaluations + steps, have = t->captured_entries;
  if (add > SIZE_MAX - have || (c->limit && (have > c->limit || add > c->limit - have)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "false-position capture exceeds whole-record limit");
  if (t->evaluation_count + evaluations > c->eval_cap) {
    size_t cap = c->eval_cap ? c->eval_cap * 2 : 16;
    while (cap < t->evaluation_count + evaluations) cap *= 2;
    void* p = datamunge_realloc(t->evaluations, cap * sizeof *t->evaluations);
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "false position: out of memory");
    t->evaluations = (datamunge_algorithms_FalsePositionEvaluation*)p;
    c->eval_cap = cap;
  }
  if (t->step_count + steps > c->step_cap) {
    size_t cap = c->step_cap ? c->step_cap * 2 : 16;
    while (cap < t->step_count + steps) cap *= 2;
    void* p = datamunge_realloc(t->steps, cap * sizeof *t->steps);
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "false position: out of memory");
    t->steps = (Step*)p;
    c->step_cap = cap;
  }
  return DATAMUNGE_OK;
}

/** @brief Invokes the callback once and records its finite value. */
static datamunge_status fp_evaluate(datamunge_algorithms_FalsePositionFunction f, void* ctx, double x, int role,
                                    Outcome* out, fp_capture* c, double* value) {
  ++out->evaluations;
  double v = 0;
  DATAMUNGE_TRY(f(ctx, x, &v));
  if (!isfinite(v)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "false-position callback returned nonfinite value");
  if (c->t) {
    datamunge_algorithms_FalsePositionEvaluation* e = &c->t->evaluations[c->t->evaluation_count++];
    e->role = role;
    e->coordinate = x;
    e->value = v;
    ++c->t->captured_entries;
  }
  *value = v;
  return DATAMUNGE_OK;
}

/** @brief Whether x * y stays finite (checked without forming it). */
static int fp_product_safe(double x, double y) {
  const double ax = fabs(x), ay = fabs(y);
  return ax <= 1 || ay <= DBL_MAX / ax;
}

/** @brief Whether x - y stays finite (checked without forming it). */
static int fp_difference_safe(double x, double y) {
  return (signbit(x) != 0) == (signbit(y) != 0) || fabs(x) <= DBL_MAX - fabs(y);
}

/** @brief |x - y|, or infinity when it exceeds the double range. */
static double fp_distance(double x, double y) { return fp_difference_safe(x, y) ? fabs(x - y) : INFINITY; }

/** @brief std::lerp for double, per the P0811R3 reference algorithm. */
static double fp_lerp(double a, double b, double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const double x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/** @brief Safe legacy secant, otherwise interpolation with scaled positive weights. */
static double fp_interpolate(double a, double b, double wa, double wb, int* guarded) {
  if (fp_product_safe(wb, a) && fp_product_safe(wa, b) && fp_difference_safe(wb, wa)) {
    const double p = wb * a, q = wa * b;
    if ((a == 0 || isnormal(p)) && (b == 0 || isnormal(q)) && fp_difference_safe(p, q)) {
      const double numerator = p - q, denominator = wb - wa;
      if (denominator != 0 && (fabs(denominator) >= 1 || fabs(numerator) <= DBL_MAX * fabs(denominator))) {
        const double c = (wb * a - wa * b) / (wb - wa);
        const double lo = b < a ? b : a, hi = a < b ? b : a;
        if (isfinite(c) && c >= lo && c <= hi) {
          *guarded = 0;
          return c;
        }
      }
    }
  }
  const double aw = fabs(wa), bw = fabs(wb);
  double fraction;
  if (aw <= bw) {
    const double ratio = aw / bw;
    fraction = ratio / (1 + ratio);
  } else {
    const double ratio = bw / aw;
    fraction = 1 / (1 + ratio);
  }
  *guarded = 1;
  return fp_lerp(a, b, fraction);
}

/** @brief Validates every control before any callback. */
static datamunge_status fp_validate(datamunge_algorithms_FalsePositionFunction f, double a, double b, const Options* o) {
  if (!f || !isfinite(a) || !isfinite(b) || !isfinite(o->residual_tolerance) || !isfinite(o->x_tolerance) ||
      o->residual_tolerance < 0 || o->x_tolerance < 0 || o->max_iterations <= 0 ||
      (o->policy != DATAMUNGE_ALGORITHMS_FALSE_POSITION_PLAIN && o->policy != DATAMUNGE_ALGORITHMS_FALSE_POSITION_ILLINOIS))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "false position requires finite endpoints/controls, supported policy, callback and "
                           "positive budget");
  return DATAMUNGE_OK;
}

/** @brief The shared kernel. */
static datamunge_status fp_execute(datamunge_algorithms_FalsePositionFunction f, void* ctx, double a, double b,
                                   const Options* options, fp_capture* cap, Outcome* out) {
  memset(out, 0, sizeof *out);
  out->radius = INFINITY;
  DATAMUNGE_TRY(fp_validate(f, a, b, options));
  DATAMUNGE_TRY(fp_admit(cap, 2, 0));
  double fa = 0, fb = 0;
  DATAMUNGE_TRY(fp_evaluate(f, ctx, a, -1, out, cap, &fa));
  DATAMUNGE_TRY(fp_evaluate(f, ctx, b, 1, out, cap, &fb));
  double wa = fa, wb = fb;
  out->a = a;
  out->b = b;
  out->f_a = fa;
  out->f_b = fb;
  out->weight_a = wa;
  out->weight_b = wb;
  if (fa == 0 || fb == 0) {
    const double root = fa == 0 ? a : b;
    out->result.converged = true;
    out->result.root = root;
    out->result.iterations = 0;
    out->result.residual = 0;
    out->stop = DATAMUNGE_ALGORITHMS_FALSE_POSITION_ENDPOINT;
    out->a = out->b = root;
    out->f_a = out->f_b = out->weight_a = out->weight_b = 0;
    out->radius = 0;
    return DATAMUNGE_OK;
  }
  if (fp_same_sign(fa, fb)) return DATAMUNGE_OK;
  int side = 0, iteration = 1;
  for (;;) {
    DATAMUNGE_TRY(fp_admit(cap, 1, 1));
    out->a = a;
    out->b = b;
    out->f_a = fa;
    out->f_b = fb;
    out->weight_a = wa;
    out->weight_b = wb;
    int guarded = 0;
    const double c = fp_interpolate(a, b, wa, wb, &guarded);
    if (guarded) ++out->guarded_interpolations;
    double fc = 0;
    DATAMUNGE_TRY(fp_evaluate(f, ctx, c, 0, out, cap, &fc));
    out->result.converged = false;
    out->result.root = c;
    out->result.iterations = iteration;
    out->result.residual = fabs(fc);
    const double da = fp_distance(c, a), db = fp_distance(c, b);
    out->radius = da < db ? db : da;
    Step step;
    memset(&step, 0, sizeof step);
    step.a = a;
    step.b = b;
    step.f_a = fa;
    step.f_b = fb;
    step.weight_a = wa;
    step.weight_b = wb;
    step.estimate = c;
    step.f_estimate = fc;
    step.radius = out->radius;
    step.guarded = guarded != 0;
    int stop = -1;
    if (fc == 0) {
      stop = DATAMUNGE_ALGORITHMS_FALSE_POSITION_EXACT_VALUE;
      out->result.converged = true;
    } else if (options->residual_tolerance > 0 && fabs(fc) < options->residual_tolerance) {
      stop = DATAMUNGE_ALGORITHMS_FALSE_POSITION_RESIDUAL;
      out->result.converged = true;
    } else if (options->x_tolerance > 0 && out->radius < options->x_tolerance) {
      stop = DATAMUNGE_ALGORITHMS_FALSE_POSITION_INTERVAL;
      out->result.converged = true;
    } else if (c == a || c == b) {
      stop = DATAMUNGE_ALGORITHMS_FALSE_POSITION_STAGNATION;
    } else if (iteration == options->max_iterations) {
      stop = DATAMUNGE_ALGORITHMS_FALSE_POSITION_ITERATION_LIMIT;
    } else if (fp_same_sign(fc, fb)) {
      b = c;
      fb = wb = fc;
      step.replaced = +1;
      if (options->policy == DATAMUNGE_ALGORITHMS_FALSE_POSITION_ILLINOIS && side == +1) {
        wa *= .5;
        step.damped = true;
        ++out->weight_halvings;
        if (wa == 0) stop = DATAMUNGE_ALGORITHMS_FALSE_POSITION_WEIGHT_UNDERFLOW;
      }
      side = +1;
    } else {
      a = c;
      fa = wa = fc;
      step.replaced = -1;
      if (options->policy == DATAMUNGE_ALGORITHMS_FALSE_POSITION_ILLINOIS && side == -1) {
        wb *= .5;
        step.damped = true;
        ++out->weight_halvings;
        if (wb == 0) stop = DATAMUNGE_ALGORITHMS_FALSE_POSITION_WEIGHT_UNDERFLOW;
      }
      side = -1;
    }
    if (cap->t) {
      cap->t->steps[cap->t->step_count++] = step;
      ++cap->t->captured_entries;
    }
    if (stop >= 0) {
      out->stop = (datamunge_algorithms_FalsePositionStop)stop;
      return DATAMUNGE_OK;
    }
    ++iteration;
  }
}

datamunge_status datamunge_algorithms_false_position_work(datamunge_algorithms_FalsePositionFunction f, void* context,
                                                          double a, double b, const Options* options, Outcome* out) {
  const Options o = options ? *options : datamunge_algorithms_FalsePositionOptions_default();
  fp_capture cap = {NULL, 0, 0, 0};
  Outcome r;
  DATAMUNGE_TRY(fp_execute(f, context, a, b, &o, &cap, &r));
  *out = r;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_FalsePositionTrace_free(Trace* t) {
  if (!t) return;
  datamunge_free(t->evaluations);
  datamunge_free(t->steps);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_false_position_trace(datamunge_algorithms_FalsePositionFunction f, void* context,
                                                           double a, double b, const Options* options,
                                                           size_t max_entries, Trace* out) {
  memset(out, 0, sizeof *out);
  const Options o = options ? *options : datamunge_algorithms_FalsePositionOptions_default();
  fp_capture cap = {out, max_entries, 0, 0};
  Outcome r;
  const datamunge_status s = fp_execute(f, context, a, b, &o, &cap, &r);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_FalsePositionTrace_free(out);
    return s;
  }
  out->outcome = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_false_position(datamunge_algorithms_FalsePositionFunction f, void* context,
                                                     double a, double b, double tol, int max_iter,
                                                     datamunge_algorithms_RootResult* out) {
  if (!isfinite(tol) || tol <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "false-position legacy tolerance must be positive finite");
  Options o;
  o.policy = DATAMUNGE_ALGORITHMS_FALSE_POSITION_ILLINOIS;
  o.residual_tolerance = tol;
  o.x_tolerance = 0;
  o.max_iterations = max_iter;
  Outcome r;
  DATAMUNGE_TRY(datamunge_algorithms_false_position_work(f, context, a, b, &o, &r));
  *out = r.result;
  return DATAMUNGE_OK;
}
