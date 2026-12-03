/** @file ellipsoid.c
 *  @brief Positive triangular central cuts and one callback-driven ellipsoid optimizer with
 *         optional actual-history capture.
 */
#include <datamunge/algorithms/ellipsoid.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_EllipsoidStateView el_view;
typedef datamunge_algorithms_EllipsoidState el_state;
typedef datamunge_algorithms_EllipsoidCut el_cut;
typedef datamunge_algorithms_EllipsoidOutcome el_outcome;
typedef datamunge_algorithms_EllipsoidTrace el_trace;

/* pi as a long double literal (std::numbers::pi_v<long double>). */
#define EL_PI 3.141592653589793238462643383279502884L

/* Size of a libstdc++ std::vector object, for the C++ max_size() geometry limits. */
#define EL_VECTOR_BYTES (3 * sizeof(void*))

/* Checked sum of logical counts. */
static datamunge_status el_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ellipsoid count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

/* Checked product of geometry counts. */
static datamunge_status el_multiply(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ellipsoid geometry overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

/* Complete logical geometry of a nonempty factored state. */
typedef struct el_geometry {
  size_t n;         /* Dimension. */
  size_t square;    /* All stored factor entries. */
  size_t triangle;  /* Lower entries, including the diagonal. */
  size_t sample;    /* Sample history cost 1+n+n*n. */
  size_t iteration; /* Oracle history cost 1+n. */
} el_geometry;

static datamunge_status el_geometry_of(size_t n, el_geometry* g) {
  size_t square = 0, next = 0, prod = 0, one_n = 0;
  if (!n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ellipsoid needs a nonempty center");
  DATAMUNGE_TRY(el_multiply(n, n, &square));
  DATAMUNGE_TRY(el_add(n, 1, &next));
  if (n > (size_t)PTRDIFF_MAX / EL_VECTOR_BYTES || square > (size_t)PTRDIFF_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ellipsoid matrix exceeds container geometry");
  DATAMUNGE_TRY(el_multiply(n, next, &prod));
  DATAMUNGE_TRY(el_add(1, n, &one_n));
  g->n = n;
  g->square = square;
  g->triangle = prod / 2;
  DATAMUNGE_TRY(el_add(one_n, square, &g->sample));
  g->iteration = next;
  return DATAMUNGE_OK;
}

static datamunge_status el_validate_center(const double* center, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(center[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ellipsoid center must be finite");
  return DATAMUNGE_OK;
}

/* Entry (i, j) of a view's factor (shape already validated). */
static double el_at(const el_view* s, size_t i, size_t j) {
  return s->lower[i].data[(ptrdiff_t)j * s->lower[i].stride];
}

static datamunge_status el_validate_state(const el_view* s, el_geometry* g) {
  DATAMUNGE_TRY(el_geometry_of(s->n, g));
  DATAMUNGE_TRY(el_validate_center(s->center, s->n));
  if (s->row_count != g->n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ellipsoid factor row count mismatch");
  for (size_t i = 0; i < g->n; ++i) {
    if (s->lower[i].size != g->n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ellipsoid factor column count mismatch");
    for (size_t j = 0; j < g->n; ++j) {
      const double x = el_at(s, i, j);
      if (!isfinite(x) || (j > i && x != 0) || (j == i && x <= 0))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ellipsoid needs finite lower factor with positive diagonal");
    }
  }
  return DATAMUNGE_OK;
}

static datamunge_status el_validate_gradient(const double* g, size_t size, size_t n) {
  if (size != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ellipsoid subgradient dimension mismatch");
  for (size_t i = 0; i < size; ++i)
    if (!isfinite(g[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ellipsoid subgradient must be finite");
  return DATAMUNGE_OK;
}

/* Finite double conversion of an extended scalar. */
static datamunge_status el_finite(long double x, double* out) {
  if (!isfinite(x) || fabsl(x) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "ellipsoid arithmetic exceeds finite double range");
  *out = (double)x;
  return DATAMUNGE_OK;
}

/* Strictly positive finite double conversion. */
static datamunge_status el_positive(long double x, double* out) {
  DATAMUNGE_TRY(el_finite(x, out));
  if (*out <= 0) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "ellipsoid positive factor/support lost representability");
  return DATAMUNGE_OK;
}

/* Log volume from n and a diagonal accessor over a validated factor. */
static datamunge_status el_log_volume_view(const el_view* s, double* out) {
  const long double n = (long double)s->n;
  long double result = n / 2 * logl(EL_PI) - lgammal(n / 2 + 1);
  for (size_t i = 0; i < s->n; ++i) result += logl((long double)el_at(s, i, i));
  return el_finite(result, out);
}

static datamunge_status el_log_volume_owned(const el_state* s, double* out) {
  const long double n = (long double)s->n;
  long double result = n / 2 * logl(EL_PI) - lgammal(n / 2 + 1);
  for (size_t i = 0; i < s->n; ++i) result += logl((long double)s->lower[i * s->n + i]);
  return el_finite(result, out);
}

/* Scaled projection in factor coordinates (unit holds n entries). */
typedef struct el_direction {
  long double* unit; /* Unit vector proportional to L^T*g (caller storage). */
  double support;    /* ||L^T*g||. */
  bool zero;         /* Exact all-zero oracle vector. */
} el_direction;

static datamunge_status el_direction_of(const el_view* s, const double* g, el_direction* d) {
  const size_t n = s->n;
  double scale = 0;
  for (size_t i = 0; i < n; ++i) {
    const double a = fabs(g[i]);
    scale = scale < a ? a : scale;
  }
  d->support = 0;
  d->zero = true;
  if (scale == 0) return DATAMUNGE_OK;
  d->zero = false;
  long double norm = 0;
  for (size_t j = 0; j < n; ++j) {
    long double value = 0;
    for (size_t i = j; i < n; ++i) value += (long double)el_at(s, i, j) * ((long double)g[i] / scale);
    if (!isfinite(value)) return datamunge_error(DATAMUNGE_OVERFLOW, "ellipsoid factor projection overflow");
    d->unit[j] = value;
    norm = hypotl(norm, value);
  }
  if (!isfinite(norm)) return datamunge_error(DATAMUNGE_OVERFLOW, "ellipsoid support norm overflow");
  if (norm <= 0) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "ellipsoid nonzero support vanished numerically");
  DATAMUNGE_TRY(el_positive((long double)scale * norm, &d->support));
  for (size_t j = 0; j < n; ++j) d->unit[j] /= norm;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_EllipsoidState_free(el_state* s) {
  if (!s) return;
  datamunge_free(s->center);
  datamunge_free(s->lower);
  s->center = NULL;
  s->lower = NULL;
  s->n = 0;
}

void datamunge_algorithms_EllipsoidCut_free(el_cut* c) {
  if (!c) return;
  datamunge_algorithms_EllipsoidState_free(&c->state);
  memset(c, 0, sizeof *c);
}

void datamunge_algorithms_EllipsoidOutcome_free(el_outcome* o) {
  if (!o) return;
  datamunge_free(o->x);
  datamunge_algorithms_EllipsoidState_free(&o->state);
  memset(o, 0, sizeof *o);
}

void datamunge_algorithms_EllipsoidTrace_free(el_trace* t) {
  if (!t) return;
  datamunge_algorithms_EllipsoidOutcome_free(&t->outcome);
  datamunge_free(t->samples);
  datamunge_free(t->sample_centers);
  datamunge_free(t->sample_lowers);
  datamunge_free(t->iterations);
  datamunge_free(t->gradients);
  memset(t, 0, sizeof *t);
}

el_view datamunge_algorithms_ellipsoid_state_view(const el_state* s, datamunge_cvec_f64* rows) {
  el_view v;
  for (size_t i = 0; i < s->n; ++i) rows[i] = datamunge_cvec_f64_of(s->lower + i * s->n, s->n);
  v.center = s->center;
  v.n = s->n;
  v.lower = rows;
  v.row_count = s->n;
  return v;
}

/* Allocates an owned zero state of dimension n (geometry already checked). */
static datamunge_status el_state_alloc(size_t n, el_state* s) {
  s->n = n;
  s->center = (double*)datamunge_alloc(n * sizeof(double));
  s->lower = (double*)datamunge_alloc(n * n * sizeof(double));
  if (!s->center || !s->lower) {
    datamunge_algorithms_EllipsoidState_free(s);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  memset(s->lower, 0, n * n * sizeof(double));
  return DATAMUNGE_OK;
}

/* Central cut of a validated view by a nonzero direction; out is zeroed by the caller. */
static datamunge_status el_cut_of(const el_view* s, const el_direction* d, el_cut* out) {
  const size_t n = s->n;
  datamunge_status st;
  long double* diagonal = NULL;
  long double* q = NULL;
  out->support_bound = d->support;
  DATAMUNGE_TRY(el_log_volume_view(s, &out->log_volume_before));
  DATAMUNGE_TRY(el_state_alloc(n, &out->state));
  double* center = out->state.center;
  double* lower = out->state.lower;
  for (size_t i = 0; i < n; ++i) {
    long double step = 0;
    for (size_t j = 0; j <= i; ++j) step += (long double)el_at(s, i, j) * d->unit[j];
    st = el_finite((long double)s->center[i] - step / (n == 1 ? 2 : (long double)n + 1), &center[i]);
    if (st) goto fail;
    out->center_changed |= center[i] != s->center[i];
  }
  if (n == 1) {
    st = el_positive((long double)el_at(s, 0, 0) / 2, &lower[0]);
    if (st) goto fail;
  } else {
    const long double nd = (long double)n, b = 2 / (nd + 1), scale = sqrtl(nd * nd / (nd * nd - 1));
    diagonal = (long double*)datamunge_alloc(n * sizeof(long double));
    q = (long double*)datamunge_alloc(n * sizeof(long double));
    if (!diagonal || !q) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
      goto fail;
    }
    long double cumulative = 0, previous = 1;
    for (size_t j = 0; j < n; ++j) {
      cumulative += d->unit[j] * d->unit[j];
      const long double sj = 1 - b * cumulative;
      if (!(sj > 0)) {
        st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "ellipsoid unit-cut factor lost positivity");
        goto fail;
      }
      diagonal[j] = sqrtl(sj / previous);
      q[j] = b * d->unit[j] / sqrtl(previous * sj);
      previous = sj;
    }
    /* chol(I-b*u*u^T) is a diagonal plus a rank-one lower part; row suffix products compute
       L*chol(I-b*u*u^T) in O(n^2) without diagonal subtraction. */
    for (size_t i = 0; i < n; ++i) {
      long double tail = 0;
      for (size_t j = i + 1; j-- > 0;) {
        const long double value = scale * ((long double)el_at(s, i, j) * diagonal[j] - q[j] * tail);
        st = i == j ? el_positive(value, &lower[i * n + j]) : el_finite(value, &lower[i * n + j]);
        if (st) goto fail;
        tail += (long double)el_at(s, i, j) * d->unit[j];
      }
    }
  }
  st = el_log_volume_owned(&out->state, &out->log_volume_after);
  if (st) goto fail;
  datamunge_free(diagonal);
  datamunge_free(q);
  return DATAMUNGE_OK;
fail:
  datamunge_free(diagonal);
  datamunge_free(q);
  datamunge_algorithms_EllipsoidCut_free(out);
  return st;
}

datamunge_status datamunge_algorithms_ellipsoid_ball(const double* center, size_t n, double radius, el_state* out) {
  el_geometry g;
  if (!isfinite(radius) || radius <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ellipsoid radius must be positive and finite");
  DATAMUNGE_TRY(el_geometry_of(n, &g));
  DATAMUNGE_TRY(el_validate_center(center, n));
  el_state s;
  DATAMUNGE_TRY(el_state_alloc(n, &s));
  memcpy(s.center, center, n * sizeof(double));
  for (size_t i = 0; i < n; ++i) s.lower[i * n + i] = radius;
  *out = s;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_ellipsoid_log_volume(const el_view* state, double* out) {
  el_geometry g;
  DATAMUNGE_TRY(el_validate_state(state, &g));
  return el_log_volume_view(state, out);
}

datamunge_status datamunge_algorithms_ellipsoid_log_volume_ratio(size_t dimension, double* out) {
  if (!dimension) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ellipsoid volume ratio needs positive dimension");
  if (dimension == 1) {
    *out = -log(2.);
    return DATAMUNGE_OK;
  }
  const long double t = 1 / (long double)dimension, square = t * t;
  long double power = t, sum = 0;
  /* log(rho) = -sum_{k>=1} n^(-(2k-1))/(2k(2k-1)); t <= 1/2. */
  for (unsigned k = 1; k <= 256; ++k) {
    const long double term = power / ((long double)(2 * k) * (2 * k - 1));
    sum += term;
    if (term <= LDBL_EPSILON * sum) break;
    power *= square;
  }
  *out = (double)(-sum);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_ellipsoid_central_cut(const el_view* state, const double* gradient,
                                                           size_t gradient_size, el_cut* out) {
  el_geometry g;
  datamunge_status st;
  DATAMUNGE_TRY(el_validate_state(state, &g));
  DATAMUNGE_TRY(el_validate_gradient(gradient, gradient_size, g.n));
  el_direction d;
  d.unit = (long double*)datamunge_alloc(g.n * sizeof(long double));
  if (!d.unit) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  st = el_direction_of(state, gradient, &d);
  if (!st && d.zero) st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ellipsoid central cut needs nonzero gradient");
  if (!st) {
    el_cut c;
    memset(&c, 0, sizeof c);
    st = el_cut_of(state, &d, &c);
    if (!st) *out = c;
  }
  datamunge_free(d.unit);
  return st;
}

datamunge_status datamunge_algorithms_ellipsoid_outline(const el_view* state, size_t segments, size_t max_segments,
                                                       datamunge_plot_DiagramPoint** out, size_t* count) {
  el_geometry g;
  size_t total = 0;
  DATAMUNGE_TRY(el_validate_state(state, &g));
  if (g.n != 2 || segments < 8)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ellipsoid outline needs dimension two and at least eight segments");
  DATAMUNGE_TRY(el_add(segments, 1, &total));
  if (total > (size_t)PTRDIFF_MAX / sizeof(datamunge_plot_DiagramPoint) || (max_segments && segments > max_segments))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ellipsoid outline sample limit exceeded");
  datamunge_plot_DiagramPoint* p = (datamunge_plot_DiagramPoint*)datamunge_alloc(total * sizeof *p);
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  const double c0 = state->center[0], c1 = state->center[1];
  const double l00 = el_at(state, 0, 0), l10 = el_at(state, 1, 0), l11 = el_at(state, 1, 1);
  for (size_t i = 0; i < segments; ++i) {
    const long double angle = 2 * EL_PI * (long double)i / (long double)segments, c = cosl(angle), s = sinl(angle);
    datamunge_status st = el_finite((long double)c0 + l00 * c, &p[i].x);
    if (!st) st = el_finite((long double)c1 + l10 * c + l11 * s, &p[i].y);
    if (st) {
      datamunge_free(p);
      return st;
    }
  }
  p[segments] = p[0];
  *out = p;
  *count = total;
  return DATAMUNGE_OK;
}

/* Growable trace storage. */
static datamunge_status el_reserve(void** p, size_t* cap, size_t need, size_t unit) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t next = *cap ? *cap : 4;
  while (next < need) {
    if (next > SIZE_MAX / 2) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    next *= 2;
  }
  if (unit && next > SIZE_MAX / unit) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  void* q = datamunge_realloc(*p, next * unit);
  if (!q) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  *p = q;
  *cap = next;
  return DATAMUNGE_OK;
}

/* History capacities of a trace under construction. */
typedef struct el_caps {
  size_t samples, centers, lowers, iterations, gradients;
} el_caps;

static datamunge_status el_capture(el_trace* trace, size_t entries, size_t cap) {
  size_t total = 0;
  if (!trace) return DATAMUNGE_OK;
  DATAMUNGE_TRY(el_add(trace->captured_entries, entries, &total));
  if (cap && total > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ellipsoid capture limit exceeded");
  trace->captured_entries = total;
  return DATAMUNGE_OK;
}

static datamunge_status el_push_sample(el_trace* t, el_caps* caps, const el_state* s, double objective,
                                       double best, double log_volume) {
  const size_t n = s->n, k = t->sample_count;
  DATAMUNGE_TRY(el_reserve((void**)&t->samples, &caps->samples, k + 1, sizeof *t->samples));
  DATAMUNGE_TRY(el_reserve((void**)&t->sample_centers, &caps->centers, k + 1, n * sizeof(double)));
  DATAMUNGE_TRY(el_reserve((void**)&t->sample_lowers, &caps->lowers, k + 1, n * n * sizeof(double)));
  memcpy(t->sample_centers + k * n, s->center, n * sizeof(double));
  memcpy(t->sample_lowers + k * n * n, s->lower, n * n * sizeof(double));
  t->samples[k].objective = objective;
  t->samples[k].best_value = best;
  t->samples[k].log_volume = log_volume;
  t->sample_count = k + 1;
  return DATAMUNGE_OK;
}

static datamunge_status el_push_iteration(el_trace* t, el_caps* caps, size_t n, size_t state_index,
                                          const double* gradient, double support, bool updated) {
  const size_t k = t->iteration_count;
  DATAMUNGE_TRY(el_reserve((void**)&t->iterations, &caps->iterations, k + 1, sizeof *t->iterations));
  DATAMUNGE_TRY(el_reserve((void**)&t->gradients, &caps->gradients, k + 1, n * sizeof(double)));
  memcpy(t->gradients + k * n, gradient, n * sizeof(double));
  t->iterations[k].state_index = state_index;
  t->iterations[k].support_bound = support;
  t->iterations[k].updated = updated;
  t->iteration_count = k + 1;
  return DATAMUNGE_OK;
}

static datamunge_status el_objective(datamunge_algorithms_EllipsoidObjective f, void* context, const double* x,
                                     size_t n, double* out) {
  double value = 0;
  DATAMUNGE_TRY(f(context, x, n, &value));
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ellipsoid objective must return finite values");
  *out = value;
  return DATAMUNGE_OK;
}

static datamunge_status el_validate_arguments(datamunge_algorithms_EllipsoidObjective f,
                                              datamunge_algorithms_EllipsoidSubgradient subgradient,
                                              const double* center, size_t n, double radius, int max_iter, double tol,
                                              el_geometry* g) {
  if (!f || !subgradient || !isfinite(radius) || radius <= 0 || max_iter < 0 || !isfinite(tol) || tol < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid ellipsoid callbacks/radius/iteration cap/tolerance");
  DATAMUNGE_TRY(el_geometry_of(n, g));
  return el_validate_center(center, n);
}

/* Shared callback/cut loop; on failure *out (and the trace history) hold partial data that
   the caller releases. */
static datamunge_status el_core(datamunge_algorithms_EllipsoidObjective f,
                                datamunge_algorithms_EllipsoidSubgradient subgradient, void* context,
                                const double* center, double radius, int max_iter, double tol, const el_geometry* g,
                                el_trace* trace, el_caps* caps, size_t cap, el_outcome* out, double* gradient,
                                long double* unit) {
  const size_t n = g->n;
  datamunge_cvec_f64* rows = NULL;
  datamunge_status st;
  memset(out, 0, sizeof *out);
  out->stop = DATAMUNGE_ALGORITHMS_ELLIPSOID_ITERATION_LIMIT;
  DATAMUNGE_TRY(datamunge_algorithms_ellipsoid_ball(center, n, radius, &out->state));
  out->x = (double*)datamunge_alloc(n * sizeof(double));
  rows = (datamunge_cvec_f64*)datamunge_alloc(n * sizeof *rows);
  if (!out->x || !rows) {
    datamunge_free(rows);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  memcpy(out->x, center, n * sizeof(double));
  out->work.objective_calls = 1;
  st = el_objective(f, context, out->state.center, n, &out->value);
  if (st) goto done;
  if (trace) {
    double lv = 0;
    st = el_log_volume_owned(&out->state, &lv);
    if (!st) st = el_push_sample(trace, caps, &out->state, out->value, out->value, lv);
    if (st) goto done;
  }
  for (int attempt = 0; attempt < max_iter; ++attempt) {
    st = el_capture(trace, g->iteration, cap);
    if (st) goto done;
    const size_t state_index = out->work.updates;
    st = el_add(out->work.subgradient_calls, 1, &out->work.subgradient_calls);
    if (st) goto done;
    out->iterations = attempt + 1;
    size_t size = n;
    st = subgradient(context, out->state.center, n, gradient, &size);
    if (!st) st = el_validate_gradient(gradient, size, n);
    if (st) goto done;
    const el_view view = datamunge_algorithms_ellipsoid_state_view(&out->state, rows);
    el_direction d;
    d.unit = unit;
    st = el_direction_of(&view, gradient, &d);
    if (st) goto done;
    out->has_support_bound = true;
    out->last_support_bound = d.support;
    if (d.zero) {
      out->stop = DATAMUNGE_ALGORITHMS_ELLIPSOID_ZERO_SUBGRADIENT;
      if (trace) st = el_push_iteration(trace, caps, n, state_index, gradient, d.support, false);
      goto done;
    }
    st = el_add(out->work.support_products, g->triangle, &out->work.support_products);
    if (st) goto done;
    if (d.support <= tol) {
      out->stop = DATAMUNGE_ALGORITHMS_ELLIPSOID_SUPPORT_TOLERANCE;
      if (trace) st = el_push_iteration(trace, caps, n, state_index, gradient, d.support, false);
      goto done;
    }
    el_cut next;
    memset(&next, 0, sizeof next);
    st = el_cut_of(&view, &d, &next);
    if (st) goto done;
    if (!next.center_changed) {
      datamunge_algorithms_EllipsoidCut_free(&next);
      out->stop = DATAMUNGE_ALGORITHMS_ELLIPSOID_CENTER_STAGNATION;
      if (trace) st = el_push_iteration(trace, caps, n, state_index, gradient, d.support, false);
      goto done;
    }
    double value = 0;
    st = el_capture(trace, g->sample, cap);
    if (!st) st = el_add(out->work.objective_calls, 1, &out->work.objective_calls);
    if (!st) st = el_objective(f, context, next.state.center, n, &value);
    if (st) {
      datamunge_algorithms_EllipsoidCut_free(&next);
      goto done;
    }
    datamunge_algorithms_EllipsoidState_free(&out->state);
    out->state = next.state;
    st = el_add(out->work.updates, 1, &out->work.updates);
    if (!st) st = el_add(out->work.factor_entries_updated, g->triangle, &out->work.factor_entries_updated);
    if (st) goto done;
    if (value < out->value) {
      out->value = value;
      memcpy(out->x, out->state.center, n * sizeof(double));
    }
    if (trace) {
      st = el_push_iteration(trace, caps, n, state_index, gradient, d.support, true);
      if (!st) st = el_push_sample(trace, caps, &out->state, value, out->value, next.log_volume_after);
      if (st) goto done;
    }
  }
  st = DATAMUNGE_OK;
done:
  datamunge_free(rows);
  return st;
}

/* Runs el_core with its scratch buffers. */
static datamunge_status el_run(datamunge_algorithms_EllipsoidObjective f,
                               datamunge_algorithms_EllipsoidSubgradient subgradient, void* context,
                               const double* center, double radius, int max_iter, double tol, const el_geometry* g,
                               el_trace* trace, size_t cap, el_outcome* out) {
  el_caps caps;
  memset(&caps, 0, sizeof caps);
  double* gradient = (double*)datamunge_alloc(g->n * sizeof(double));
  long double* unit = (long double*)datamunge_alloc(g->n * sizeof(long double));
  datamunge_status st;
  if (!gradient || !unit) st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  else st = el_core(f, subgradient, context, center, radius, max_iter, tol, g, trace, &caps, cap, out, gradient, unit);
  datamunge_free(gradient);
  datamunge_free(unit);
  if (st) datamunge_algorithms_EllipsoidOutcome_free(out);
  return st;
}

datamunge_status datamunge_algorithms_ellipsoid_minimize_work(datamunge_algorithms_EllipsoidObjective f,
                                                             datamunge_algorithms_EllipsoidSubgradient subgradient,
                                                             void* context, const double* center, size_t n,
                                                             double radius, int max_iter, double tol,
                                                             el_outcome* out) {
  el_geometry g;
  DATAMUNGE_TRY(el_validate_arguments(f, subgradient, center, n, radius, max_iter, tol, &g));
  el_outcome o;
  DATAMUNGE_TRY(el_run(f, subgradient, context, center, radius, max_iter, tol, &g, NULL, 0, &o));
  *out = o;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_ellipsoid_minimize_trace(datamunge_algorithms_EllipsoidObjective f,
                                                              datamunge_algorithms_EllipsoidSubgradient subgradient,
                                                              void* context, const double* center, size_t n,
                                                              double radius, int max_iter, double tol,
                                                              size_t max_entries, el_trace* out) {
  el_geometry g;
  DATAMUNGE_TRY(el_validate_arguments(f, subgradient, center, n, radius, max_iter, tol, &g));
  el_trace t;
  memset(&t, 0, sizeof t);
  t.n = n;
  DATAMUNGE_TRY(el_capture(&t, g.sample, max_entries));
  const datamunge_status st =
      el_run(f, subgradient, context, center, radius, max_iter, tol, &g, &t, max_entries, &t.outcome);
  if (st) {
    datamunge_algorithms_EllipsoidTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}
