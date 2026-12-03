/** @file thomas.c
 *  @brief Checked tridiagonal sweeps and sine-forcing example assembly (C port of thomas.cpp). */
#include <datamunge/algorithms/thomas.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

#define THOMAS_PI 3.141592653589793238462643383279502884 /* std::numbers::pi */

datamunge_algorithms_ThomasOptions datamunge_algorithms_ThomasOptions_default(void) {
  datamunge_algorithms_ThomasOptions o = {1000000, 1000000};
  return o;
}

void datamunge_algorithms_ThomasRun_free(datamunge_algorithms_ThomasRun* run) {
  if (!run) return;
  datamunge_free(run->x);
  datamunge_free(run->diagonal);
  datamunge_free(run->rhs);
  datamunge_free(run->residual);
  datamunge_free(run->steps);
  memset(run, 0, sizeof *run);
}

void datamunge_algorithms_ThomasGrid_free(datamunge_algorithms_ThomasGrid* grid) {
  if (!grid) return;
  datamunge_free(grid->sub);
  datamunge_free(grid->diagonal);
  datamunge_free(grid->super);
  datamunge_free(grid->rhs);
  datamunge_free(grid->coordinates);
  datamunge_free(grid->exact);
  memset(grid, 0, sizeof *grid);
}

#define FIN(dst, expr)                                                    \
  do {                                                                    \
    double fin_v_ = (expr);                                               \
    if (!isfinite(fin_v_)) {                                              \
      st = datamunge_error(DATAMUNGE_OVERFLOW, "Thomas arithmetic");      \
      goto fail;                                                          \
    }                                                                     \
    dst = fin_v_;                                                         \
  } while (0)

#define PIVOT(x)                                                          \
  do {                                                                    \
    if ((x) == 0) {                                                       \
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Thomas zero pivot");  \
      goto fail;                                                          \
    }                                                                     \
  } while (0)

static datamunge_status record(datamunge_algorithms_ThomasRun* r, size_t max_records, bool backward, size_t row,
                               double multiplier, double pivot, double rhs, double value) {
  datamunge_algorithms_ThomasStep* s;
  if (max_records && r->step_count >= max_records) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Thomas history");
  s = &r->steps[r->step_count++];
  s->backward = backward;
  s->row = row;
  s->multiplier = multiplier;
  s->pivot = pivot;
  s->rhs = rhs;
  s->value = value;
  return DATAMUNGE_OK;
}

static datamunge_status execute(const double* sub, const double* diag, const double* super, const double* rhs,
                                size_t n, const datamunge_algorithms_ThomasOptions* options, int capture,
                                datamunge_algorithms_ThomasRun* out) {
  datamunge_algorithms_ThomasOptions o = options ? *options : datamunge_algorithms_ThomasOptions_default();
  datamunge_algorithms_ThomasRun r;
  datamunge_status st = DATAMUNGE_OK;
  const double* arrays[4];
  size_t i, a;
  memset(out, 0, sizeof *out);
  memset(&r, 0, sizeof r);
  arrays[0] = sub;
  arrays[1] = diag;
  arrays[2] = super;
  arrays[3] = rhs;
  for (a = 0; a < 4; ++a)
    for (i = 0; i < n; ++i)
      if (!isfinite(arrays[a][i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Thomas finite inputs");
  if (o.max_rows && n > o.max_rows) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Thomas rows");
  if (!n) return DATAMUNGE_OK;
  r.n = n;
  r.diagonal = (double*)datamunge_alloc(n * sizeof(double));
  r.rhs = (double*)datamunge_alloc(n * sizeof(double));
  r.x = (double*)datamunge_calloc(n, sizeof(double));
  r.residual = (double*)datamunge_calloc(n, sizeof(double));
  if (capture) {
    size_t cap = 2 * n - 1; /* n - 1 forward and n backward records */
    if (o.max_records && cap > o.max_records) cap = o.max_records;
    r.steps = (datamunge_algorithms_ThomasStep*)datamunge_alloc((cap ? cap : 1) * sizeof *r.steps);
  }
  if (!r.diagonal || !r.rhs || !r.x || !r.residual || (capture && !r.steps)) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "Thomas: out of memory");
    goto fail;
  }
  memcpy(r.diagonal, diag, n * sizeof(double));
  memcpy(r.rhs, rhs, n * sizeof(double));
  for (i = 1; i < n; ++i) {
    double w, t;
    PIVOT(r.diagonal[i - 1]);
    FIN(w, sub[i] / r.diagonal[i - 1]);
    ++r.divisions;
    FIN(t, w * super[i - 1]);
    FIN(r.diagonal[i], r.diagonal[i] - t);
    FIN(t, w * r.rhs[i - 1]);
    FIN(r.rhs[i], r.rhs[i] - t);
    ++r.eliminations;
    if (capture && (st = record(&r, o.max_records, false, i, w, r.diagonal[i], r.rhs[i], 0)) != DATAMUNGE_OK)
      goto fail;
  }
  for (i = n; i-- > 0;) {
    double value, t;
    PIVOT(r.diagonal[i]);
    value = r.rhs[i];
    if (i + 1 < n) {
      FIN(t, super[i] * r.x[i + 1]);
      FIN(value, value - t);
    }
    FIN(r.x[i], value / r.diagonal[i]);
    ++r.divisions;
    ++r.substitutions;
    if (capture && (st = record(&r, o.max_records, true, i, 0, r.diagonal[i], r.rhs[i], r.x[i])) != DATAMUNGE_OK)
      goto fail;
  }
  for (i = 0; i < n; ++i) {
    double value, t;
    FIN(value, diag[i] * r.x[i]);
    if (i) {
      FIN(t, sub[i] * r.x[i - 1]);
      FIN(value, value + t);
    }
    if (i + 1 < n) {
      FIN(t, super[i] * r.x[i + 1]);
      FIN(value, value + t);
    }
    FIN(r.residual[i], rhs[i] - value);
    FIN(r.residual_norm, hypot(r.residual_norm, r.residual[i]));
  }
  *out = r;
  return DATAMUNGE_OK;
fail:
  datamunge_algorithms_ThomasRun_free(&r);
  return st;
}

datamunge_status datamunge_algorithms_thomas_run(const double* sub, const double* diag, const double* super,
                                                 const double* rhs, size_t n,
                                                 const datamunge_algorithms_ThomasOptions* options,
                                                 datamunge_algorithms_ThomasRun* out) {
  return execute(sub, diag, super, rhs, n, options, 0, out);
}

datamunge_status datamunge_algorithms_thomas_trace(const double* sub, const double* diag, const double* super,
                                                   const double* rhs, size_t n,
                                                   const datamunge_algorithms_ThomasOptions* options,
                                                   datamunge_algorithms_ThomasRun* out) {
  return execute(sub, diag, super, rhs, n, options, 1, out);
}

datamunge_status datamunge_algorithms_thomas_poisson_example(size_t n, datamunge_algorithms_ThomasGrid* out) {
  datamunge_algorithms_ThomasGrid g;
  double h;
  size_t i, m;
  memset(out, 0, sizeof *out);
  if (n > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Thomas fixture rows");
  memset(&g, 0, sizeof g);
  m = n ? n : 1;
  g.n = n;
  g.sub = (double*)datamunge_alloc(m * sizeof(double));
  g.diagonal = (double*)datamunge_alloc(m * sizeof(double));
  g.super = (double*)datamunge_alloc(m * sizeof(double));
  g.rhs = (double*)datamunge_alloc(m * sizeof(double));
  g.coordinates = (double*)datamunge_alloc(m * sizeof(double));
  g.exact = (double*)datamunge_alloc(m * sizeof(double));
  if (!g.sub || !g.diagonal || !g.super || !g.rhs || !g.coordinates || !g.exact) {
    datamunge_algorithms_ThomasGrid_free(&g);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Thomas fixture: out of memory");
  }
  h = 1. / (double)(n + 1);
  for (i = 0; i < n; ++i) {
    g.coordinates[i] = (double)(i + 1) * h;
    g.exact[i] = sin(THOMAS_PI * g.coordinates[i]);
    g.sub[i] = i == 0 ? 0 : -1 / (h * h);
    g.super[i] = i + 1 == n ? 0 : -1 / (h * h);
    g.diagonal[i] = 2 / (h * h);
    g.rhs[i] = THOMAS_PI * THOMAS_PI * g.exact[i];
  }
  *out = g;
  return DATAMUNGE_OK;
}
