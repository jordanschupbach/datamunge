/** @file crank_nicolson.c
 *  @brief Shared validated CN evolution with one Thomas factorization (see crank_nicolson.h). */
#include <datamunge/algorithms/crank_nicolson.h>
#include <datamunge/base/alloc.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Overflow status for a nonfinite or unrepresentable result. */
static datamunge_status heat_overflow(void) {
  return datamunge_error(DATAMUNGE_OVERFLOW, "heat: nonfinite or unrepresentable arithmetic");
}

/** @brief Stores @p value in @p out when it fits finite double storage. */
static datamunge_status heat_finite(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX) return heat_overflow();
  *out = (double)value;
  return DATAMUNGE_OK;
}

/** @brief Checked size sum. */
static datamunge_status heat_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "heat: size sum overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief Checked size product. */
static datamunge_status heat_multiply(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "heat: size product overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

/** @brief Allocates @p n doubles (n > 0). */
static double* heat_alloc(size_t n) {
  if (n > SIZE_MAX / sizeof(double)) return NULL;
  return datamunge_alloc(n * sizeof(double));
}

/** @brief Validates parameters and derives the grid. */
static datamunge_status heat_grid(double L, double D, int nx, double dt, int nsteps, datamunge_algorithms_HeatGrid* g) {
  if (!isfinite(L) || L <= 0 || !isfinite(D) || D < 0 || !isfinite(dt) || dt < 0 || nx < 1 || nsteps < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "heat: invalid grid or time parameters");
  if ((uintmax_t)nx > SIZE_MAX || (uintmax_t)nsteps > SIZE_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "heat: dimension not representable");
  const size_t n = (size_t)nx;
  size_t tmp = 0;
  DATAMUNGE_TRY(heat_add(n, 2, &tmp));
  DATAMUNGE_TRY(heat_multiply(n, (size_t)nsteps, &tmp));
  double dx = 0;
  DATAMUNGE_TRY(heat_finite((long double)L / ((long double)nx + 1), &dx));
  const double span = nx * dx;
  if (dx == 0 || !isfinite(span) || span >= L)
    return datamunge_error(DATAMUNGE_OVERFLOW, "heat: rounded grid loses interior coordinates");
  double ratio = 0;
  DATAMUNGE_TRY(heat_finite(((long double)D * dt) / (2 * (long double)dx * dx), &ratio));
  if (D > 0 && dt > 0 && ratio == 0) return datamunge_error(DATAMUNGE_OVERFLOW, "heat: positive ratio underflow");
  double diag = 0;
  const double diag_value = 1. + 2. * ratio;
  DATAMUNGE_TRY(heat_finite(diag_value, &diag));
  double time = 0;
  DATAMUNGE_TRY(heat_finite((long double)dt * nsteps, &time));
  g->length = L;
  g->diffusivity = D;
  g->interior_points = nx;
  g->dx = dx;
  g->dt = dt;
  g->r = ratio;
  g->steps = nsteps;
  g->final_time = time;
  return DATAMUNGE_OK;
}

/** @brief Fills nx+2 coordinates with exact endpoints. */
static void heat_coordinates(const datamunge_algorithms_HeatGrid* g, double* x) {
  const size_t size = (size_t)g->interior_points + 2;
  x[0] = 0;
  for (size_t i = 1; i + 1 < size; ++i) x[i] = i * g->dx;
  x[size - 1] = g->length;
}

/** @brief Records one state: profile into @p profile (nx+2), diagnostics into @p s. */
static datamunge_status heat_state(const double* u, size_t n, const double* rhs, const datamunge_algorithms_HeatGrid* g,
                                   int index, double* profile, datamunge_algorithms_HeatStep* s) {
  s->index = index;
  DATAMUNGE_TRY(heat_finite((long double)index * g->dt, &s->time));
  profile[0] = 0;
  memcpy(profile + 1, u, n * sizeof(double));
  profile[n + 1] = 0;
  s->profile = profile;
  s->rhs = rhs;
  s->rms = 0;
  s->max_abs = 0;
  s->scaled_residual = 0;
  for (size_t i = 0; i < n; ++i) {
    const double a = fabs(u[i]);
    if (s->max_abs < a) s->max_abs = a;
  }
  if (s->max_abs) {
    long double sum = 0;
    for (size_t i = 0; i < n; ++i) {
      const long double z = (long double)u[i] / s->max_abs;
      sum += z * z;
    }
    DATAMUNGE_TRY(heat_finite((long double)s->max_abs * sqrtl(sum / n), &s->rms));
  }
  if (rhs) {
    const long double r = g->r, diagonal = 1. + 2. * g->r;
    for (size_t i = 0; i < n; ++i) {
      const long double center = diagonal * u[i];
      const long double left = i ? r * u[i - 1] : 0;
      const long double right = i + 1 < n ? r * u[i + 1] : 0;
      const long double residual = fabsl(center - left - right - rhs[i]);
      const long double scale = fabsl(center) + fabsl(left) + fabsl(right) + fabsl((long double)rhs[i]);
      double value = 0;
      if (scale) DATAMUNGE_TRY(heat_finite(residual / scale, &value));
      if (s->scaled_residual < value) s->scaled_residual = value;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Working storage of one evolution. */
typedef struct heat_work {
  double *u, *rhs, *reduced, *next, *pivots, *multipliers;
} heat_work;

/** @brief Releases working storage. */
static void heat_work_free(heat_work* w) {
  datamunge_free(w->u);
  datamunge_free(w->rhs);
  datamunge_free(w->reduced);
  datamunge_free(w->next);
  datamunge_free(w->pivots);
  datamunge_free(w->multipliers);
}

/** @brief The sole sampled CN/Thomas recurrence; final interior values end in w->u. */
static datamunge_status heat_kernel(datamunge_algorithms_heat_profile_fn u0, void* user,
                                    const datamunge_algorithms_HeatGrid* g, heat_work* w,
                                    datamunge_algorithms_CrankNicolsonHeatTrace* trace) {
  const size_t n = (size_t)g->interior_points;
  w->u = heat_alloc(n);
  if (!w->u) return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < n; ++i) {
    DATAMUNGE_TRY(u0(user, (i + 1) * g->dx, &w->u[i]));
    if (!isfinite(w->u[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "heat: nonfinite initial profile");
  }
  const size_t steps = (size_t)g->steps;
  if (trace) {
    trace->grid = *g;
    trace->coordinates = heat_alloc(n + 2);
    trace->state_count = steps + 1;
    trace->states = datamunge_alloc((steps + 1) * sizeof(datamunge_algorithms_HeatStep));
    trace->profiles = heat_alloc((n + 2) * (steps + 1));
    if (steps) trace->rhs = heat_alloc(n * steps);
    if (!trace->coordinates || !trace->states || !trace->profiles || (steps && !trace->rhs)) return DATAMUNGE_NO_MEMORY;
    heat_coordinates(g, trace->coordinates);
    DATAMUNGE_TRY(heat_state(w->u, n, NULL, g, 0, trace->profiles, &trace->states[0]));
  }
  const double r = g->r, diagonal = 1. + 2. * r;
  if (g->steps) {
    w->pivots = heat_alloc(n);
    w->multipliers = heat_alloc(n);
    if (!w->pivots || !w->multipliers) return DATAMUNGE_NO_MEMORY;
    for (size_t i = 0; i < n; ++i) {
      w->pivots[i] = diagonal;
      w->multipliers[i] = 0;
    }
    for (size_t i = 1; i < n; ++i) {
      const double m = -r / w->pivots[i - 1];
      DATAMUNGE_TRY(heat_finite(m, &w->multipliers[i]));
      const double p = w->pivots[i] - w->multipliers[i] * (-r);
      DATAMUNGE_TRY(heat_finite(p, &w->pivots[i]));
      if (w->pivots[i] <= 0) return datamunge_error(DATAMUNGE_OVERFLOW, "heat: nonpositive Thomas pivot");
    }
    if (trace) {
      trace->pivots = heat_alloc(n);
      trace->multipliers = heat_alloc(n);
      if (!trace->pivots || !trace->multipliers) return DATAMUNGE_NO_MEMORY;
      memcpy(trace->pivots, w->pivots, n * sizeof(double));
      memcpy(trace->multipliers, w->multipliers, n * sizeof(double));
      trace->factorizations = 1;
    }
  }
  w->rhs = heat_alloc(n);
  w->reduced = heat_alloc(n);
  w->next = heat_alloc(n);
  if (!w->rhs || !w->reduced || !w->next) return DATAMUNGE_NO_MEMORY;
  for (int step = 0; step < g->steps; ++step) {
    double* u = w->u;
    for (size_t i = 0; i < n; ++i) {
      const double left = i ? u[i - 1] : 0, right = i + 1 < n ? u[i + 1] : 0;
      const double v = r * left + (1. - 2. * r) * u[i] + r * right;
      DATAMUNGE_TRY(heat_finite(v, &w->rhs[i]));
    }
    memcpy(w->reduced, w->rhs, n * sizeof(double));
    for (size_t i = 1; i < n; ++i) {
      const double v = w->reduced[i] - w->multipliers[i] * w->reduced[i - 1];
      DATAMUNGE_TRY(heat_finite(v, &w->reduced[i]));
    }
    {
      const double v = w->reduced[n - 1] / w->pivots[n - 1];
      DATAMUNGE_TRY(heat_finite(v, &w->next[n - 1]));
    }
    for (size_t i = n - 1; i-- > 0;) {
      const double v = (w->reduced[i] - (-r) * w->next[i + 1]) / w->pivots[i];
      DATAMUNGE_TRY(heat_finite(v, &w->next[i]));
    }
    double* t = w->u;
    w->u = w->next;
    w->next = t;
    if (trace) {
      double* stored_rhs = trace->rhs + (size_t)step * n;
      memcpy(stored_rhs, w->rhs, n * sizeof(double));
      DATAMUNGE_TRY(heat_state(w->u, n, stored_rhs, g, step + 1, trace->profiles + (size_t)(step + 1) * (n + 2),
                               &trace->states[step + 1]));
      ++trace->solves;
      trace->rhs_entries += n;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_crank_nicolson_heat(datamunge_algorithms_heat_profile_fn u0, void* user, double L,
                                                          double D, int nx, double dt, int nsteps, double** out,
                                                          size_t* count) {
  *out = NULL;
  *count = 0;
  if (!u0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "heat: empty initial-profile callback");
  datamunge_algorithms_HeatGrid g = {0};
  DATAMUNGE_TRY(heat_grid(L, D, nx, dt, nsteps, &g));
  heat_work w = {0};
  datamunge_status s = heat_kernel(u0, user, &g, &w, NULL);
  if (s == DATAMUNGE_OK) {
    const size_t n = (size_t)nx;
    double* result = heat_alloc(n + 2);
    if (!result) {
      s = DATAMUNGE_NO_MEMORY;
    } else {
      result[0] = 0;
      memcpy(result + 1, w.u, n * sizeof(double));
      result[n + 1] = 0;
      *out = result;
      *count = n + 2;
    }
  }
  heat_work_free(&w);
  return s;
}

datamunge_status datamunge_algorithms_crank_nicolson_heat_trace(datamunge_algorithms_heat_profile_fn u0, void* user,
                                                                double L, double D, int nx, double dt, int nsteps,
                                                                size_t max_values,
                                                                datamunge_algorithms_CrankNicolsonHeatTrace* out) {
  memset(out, 0, sizeof *out);
  if (!u0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "heat: empty initial-profile callback");
  datamunge_algorithms_HeatGrid g;
  DATAMUNGE_TRY(heat_grid(L, D, nx, dt, nsteps, &g));
  const size_t n = (size_t)nx, steps = (size_t)nsteps;
  size_t a = 0, b = 0, c = 0, d = 0, values = 0;
  DATAMUNGE_TRY(heat_add(n, 2, &a));
  DATAMUNGE_TRY(heat_add(steps, 1, &b));
  DATAMUNGE_TRY(heat_multiply(a, b, &c));
  DATAMUNGE_TRY(heat_multiply(n, steps, &d));
  DATAMUNGE_TRY(heat_add(c, d, &values));
  if (max_values && values > max_values)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "heat: complete history budget exceeded");
  heat_work w = {0};
  datamunge_status s = heat_kernel(u0, user, &g, &w, out);
  heat_work_free(&w);
  if (s != DATAMUNGE_OK) datamunge_algorithms_CrankNicolsonHeatTrace_free(out);
  return s;
}

void datamunge_algorithms_CrankNicolsonHeatTrace_free(datamunge_algorithms_CrankNicolsonHeatTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->coordinates);
  datamunge_free(trace->pivots);
  datamunge_free(trace->multipliers);
  datamunge_free(trace->states);
  datamunge_free(trace->profiles);
  datamunge_free(trace->rhs);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_heat_sine_mode(double L, double D, int nx, int mode, double dt, int nsteps,
                                                     datamunge_algorithms_HeatSineMode* out) {
  memset(out, 0, sizeof *out);
  if (mode < 1 || mode > nx) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "heat: mode outside [1,nx]");
  datamunge_algorithms_HeatGrid g;
  DATAMUNGE_TRY(heat_grid(L, D, nx, dt, nsteps, &g));
  out->grid = g;
  out->mode = mode;
  const size_t n = (size_t)nx, size = n + 2;
  double* block = heat_alloc(5 * size);
  if (!block) {
    memset(out, 0, sizeof *out);
    return DATAMUNGE_NO_MEMORY;
  }
  for (size_t i = 0; i < 5 * size; ++i) block[i] = 0;
  out->size = size;
  out->coordinates = block;
  out->initial = block + size;
  out->continuous = block + 2 * size;
  out->semidiscrete = block + 3 * size;
  out->discrete = block + 4 * size;
  out->amplification = 1;
  heat_coordinates(&g, out->coordinates);
  datamunge_status s;
  const long double pi = acosl(-1.L), angle = mode * pi / (2 * ((long double)nx + 1)), sn = sinl(angle);
  s = heat_finite(-4 * (long double)D * sn * sn / ((long double)g.dx * g.dx), &out->eigenvalue);
  if (s != DATAMUNGE_OK) goto fail;
  const long double z = -(long double)dt * out->eigenvalue / 2;
  s = heat_finite((1 - z) / (1 + z), &out->amplification);
  if (s != DATAMUNGE_OK) goto fail;
  const long double discrete = powl((long double)out->amplification, (long double)nsteps);
  const long double wave = mode * pi / L;
  const long double continuous = expl(-(long double)D * wave * wave * g.final_time);
  const long double spatial = expl((long double)out->eigenvalue * g.final_time);
  for (size_t i = 1; i <= n; ++i) {
    out->initial[i] = sin((double)(mode * pi * i / ((long double)nx + 1)));
    s = heat_finite(continuous * out->initial[i], &out->continuous[i]);
    if (s != DATAMUNGE_OK) goto fail;
    s = heat_finite(spatial * out->initial[i], &out->semidiscrete[i]);
    if (s != DATAMUNGE_OK) goto fail;
    s = heat_finite(discrete * out->initial[i], &out->discrete[i]);
    if (s != DATAMUNGE_OK) goto fail;
  }
  return DATAMUNGE_OK;
fail:
  datamunge_algorithms_HeatSineMode_free(out);
  return s;
}

void datamunge_algorithms_HeatSineMode_free(datamunge_algorithms_HeatSineMode* mode) {
  if (!mode) return;
  datamunge_free(mode->coordinates);
  memset(mode, 0, sizeof *mode);
}

datamunge_status datamunge_algorithms_heat_profile_error(const double* actual, size_t actual_size,
                                                         const double* reference, size_t reference_size, double* out) {
  if (actual_size != reference_size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "heat: profile size mismatch");
  long double maximum = 0;
  for (size_t i = 0; i < actual_size; ++i) {
    if (!isfinite(actual[i]) || !isfinite(reference[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "heat: nonfinite comparison value");
    const long double d = fabsl((long double)actual[i] - reference[i]);
    if (maximum < d) maximum = d;
  }
  return heat_finite(maximum, out);
}
