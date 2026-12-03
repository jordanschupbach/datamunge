/** @file trapezoidal_ode.c
 *  @brief Finite-difference Newton solves with residual-based step acceptance. */
#include <datamunge/algorithms/trapezoidal_ode.h>
#include <datamunge/base/alloc.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Grows a dynamic array so that index @p n fits. */
static datamunge_status grow(void** data, size_t* cap, size_t n, size_t elem) {
  if (n < *cap) return DATAMUNGE_OK;
  size_t next = *cap ? *cap * 2 : 8;
  if (next > SIZE_MAX / elem) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  void* p = datamunge_realloc(*data, next * elem);
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  *data = p;
  *cap = next;
  return DATAMUNGE_OK;
}

/** @brief Exact, monotonic linear interpolation (P0811 semantics of std::lerp). */
static double lerp(double a, double b, double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const double x = a + t * (b - a);
  if ((t > 1) == (b > a)) return b < x ? x : b;
  return x < b ? x : b;
}

/** @brief Narrows a finite widened result or fails. */
static datamunge_status narrow(long double x, double* out) {
  if (!isfinite(x) || fabsl(x) > DBL_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "trapezoidal arithmetic");
  *out = (double)x;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_TrapezoidRun_free(datamunge_algorithms_TrapezoidRun* run) {
  if (!run) return;
  datamunge_free(run->trajectory);
  datamunge_free(run->steps);
  datamunge_free(run->newton);
  memset(run, 0, sizeof *run);
}

/** @brief Integration state shared by the helpers. */
typedef struct state {
  datamunge_algorithms_trapezoid_rhs f;
  void* user;
  datamunge_algorithms_TrapezoidOptions o;
  int capture;
  datamunge_algorithms_TrapezoidRun r;
  size_t traj_cap, steps_cap, newton_cap;
} state;

/** @brief Checked, counted RHS evaluation. */
static datamunge_status value(state* s, double time, double y, double* out) {
  if (s->r.evaluations == SIZE_MAX || (s->o.max_evaluations && s->r.evaluations >= s->o.max_evaluations))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "trapezoidal evaluations");
  ++s->r.evaluations;
  double v = 0;
  DATAMUNGE_TRY(s->f(s->user, time, y, &v));
  if (!isfinite(v)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "trapezoidal finite RHS");
  *out = v;
  return DATAMUNGE_OK;
}

/** @brief Residual threshold test. */
static int small(const state* s, double g, double previous, double candidate) {
  double a = fabs(previous), b = fabs(candidate);
  long double threshold = (long double)s->o.absolute_tolerance + (long double)s->o.relative_tolerance * (a < b ? b : a);
  return fabsl((long double)g) <= threshold;
}

/** @brief Retains one Newton attempt under the record policy. */
static datamunge_status record(state* s, const datamunge_algorithms_TrapezoidNewton* e) {
  if (!s->capture) return DATAMUNGE_OK;
  if (s->o.max_records && s->r.newton_size >= s->o.max_records)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "trapezoidal Newton history");
  DATAMUNGE_TRY(grow((void**)&s->r.newton, &s->newton_cap, s->r.newton_size, sizeof *e));
  s->r.newton[s->r.newton_size++] = *e;
  return DATAMUNGE_OK;
}

/** @brief Appends an accepted state. */
static datamunge_status push_point(state* s, double t, double y) {
  DATAMUNGE_TRY(grow((void**)&s->r.trajectory, &s->traj_cap, s->r.trajectory_size, sizeof *s->r.trajectory));
  s->r.trajectory[s->r.trajectory_size].t = t;
  s->r.trajectory[s->r.trajectory_size].y = y;
  ++s->r.trajectory_size;
  return DATAMUNGE_OK;
}

/** @brief Appends an attempted step. */
static datamunge_status push_step(state* s, const datamunge_algorithms_TrapezoidStep* step) {
  DATAMUNGE_TRY(grow((void**)&s->r.steps, &s->steps_cap, s->r.steps_size, sizeof *step));
  s->r.steps[s->r.steps_size++] = *step;
  return DATAMUNGE_OK;
}

/** @brief Implicit equation residual. */
static datamunge_status equation(double candidate, double y, double h, double fn, double rhs, double* out) {
  return narrow((long double)candidate - y - (long double)h / 2 * ((long double)fn + rhs), out);
}

/** @brief The integration loop. */
static datamunge_status execute(state* s, double y0, double t0, double t1, int count) {
  const datamunge_algorithms_TrapezoidOptions* o = &s->o;
  DATAMUNGE_TRY(push_point(s, t0, y0));
  double y = y0, t = t0;
  for (int n = 0; n < count; ++n) {
    double tn = n + 1 == count ? t1 : lerp(t0, t1, (double)(n + 1) / count);
    double h = 0;
    DATAMUNGE_TRY(narrow((long double)tn - t, &h));
    datamunge_algorithms_TrapezoidStep step;
    memset(&step, 0, sizeof step);
    step.time_before = t;
    step.time_after = tn;
    step.previous = y;
    if (!h) {
      step.predictor = step.candidate = y;
      step.converged = 1;
      DATAMUNGE_TRY(push_step(s, &step));
      DATAMUNGE_TRY(push_point(s, tn, y));
      ++s->r.completed_steps;
      t = tn;
      continue;
    }
    double fn = 0, Y = 0, fY = 0;
    DATAMUNGE_TRY(value(s, t, y, &fn));
    DATAMUNGE_TRY(narrow((long double)y + (long double)h * fn, &Y));
    DATAMUNGE_TRY(value(s, tn, Y, &fY));
    double g = 0;
    DATAMUNGE_TRY(equation(Y, y, h, fn, fY, &g));
    step.rhs_before = fn;
    step.predictor = Y;
    int converged = small(s, g, y, Y);
    const char* failure = "Newton iteration limit";
    int updates = 0;
    for (int it = 0; !converged && it < o->max_newton_iterations; ++it) {
      double eps = 1e-8 * (fabs(Y) + 1e-8);
      double perturbed = Y + eps;
      if (!isfinite(perturbed) || perturbed == Y) perturbed = nextafter(Y, 0.);
      if (perturbed == Y) {
        failure = "precision exhausted";
        break;
      }
      double fp = 0;
      DATAMUNGE_TRY(value(s, tn, perturbed, &fp));
      double delta = perturbed - Y;
      double gp = 0;
      DATAMUNGE_TRY(narrow(1 - (long double)h / 2 * ((long double)fp - fY) / delta, &gp));
      datamunge_algorithms_TrapezoidNewton event;
      memset(&event, 0, sizeof event);
      event.step = (size_t)n;
      event.iteration = it + 1;
      event.guess = Y;
      event.residual = g;
      event.perturbation = perturbed;
      event.perturbed_rhs = fp;
      event.derivative = gp;
      event.corrected = 0;
      event.next = Y;
      event.residual_after = g;
      if (gp == 0) {
        failure = "zero Newton derivative";
        DATAMUNGE_TRY(record(s, &event));
        break;
      }
      double next = 0;
      DATAMUNGE_TRY(narrow((long double)Y - (long double)g / gp, &next));
      int stalled = next == Y;
      double fnext = 0, after = 0;
      DATAMUNGE_TRY(value(s, tn, next, &fnext));
      DATAMUNGE_TRY(equation(next, y, h, fn, fnext, &after));
      ++updates;
      ++s->r.newton_updates;
      event.corrected = 1;
      event.next = next;
      event.residual_after = after;
      DATAMUNGE_TRY(record(s, &event));
      Y = next;
      fY = fnext;
      g = after;
      converged = small(s, g, y, Y);
      if (!converged && stalled) {
        failure = "precision exhausted";
        break;
      }
    }
    step.candidate = Y;
    step.residual = g;
    step.iterations = updates;
    step.converged = converged;
    DATAMUNGE_TRY(push_step(s, &step));
    if (!converged) {
      s->r.stop = failure;
      return DATAMUNGE_OK;
    }
    y = Y;
    t = tn;
    DATAMUNGE_TRY(push_point(s, t, y));
    ++s->r.completed_steps;
  }
  s->r.converged = 1;
  s->r.stop = "complete";
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_trapezoidal_ode_run(
    datamunge_algorithms_trapezoid_rhs f, void* user, double y0, double t0, double t1, int count,
    datamunge_algorithms_TrapezoidOptions o, int capture, datamunge_algorithms_TrapezoidRun* out) {
  memset(out, 0, sizeof *out);
  if (!f || !isfinite(y0) || !isfinite(t0) || !isfinite(t1) || count <= 0 || o.max_newton_iterations < 0 ||
      !isfinite(o.absolute_tolerance) || o.absolute_tolerance < 0 || !isfinite(o.relative_tolerance) ||
      o.relative_tolerance < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "trapezoidal complete controls");
  if (o.max_steps && (size_t)count > o.max_steps) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "trapezoidal grid");
  state s;
  memset(&s, 0, sizeof s);
  s.f = f;
  s.user = user;
  s.o = o;
  s.capture = capture;
  s.r.stop = "";
  datamunge_status st = execute(&s, y0, t0, t1, count);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_TrapezoidRun_free(&s.r);
    return st;
  }
  *out = s.r;
  return DATAMUNGE_OK;
}
