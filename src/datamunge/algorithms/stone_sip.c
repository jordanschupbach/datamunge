/** @file stone_sip.c
 *  @brief SIP incomplete factorization and correction loop (C port of stone_sip.cpp). */
#include <datamunge/algorithms/stone_sip.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

datamunge_algorithms_StoneOptions datamunge_algorithms_StoneOptions_default(void) {
  datamunge_algorithms_StoneOptions o = {.92, 2000, 1e-10, 1000000, 200000000, 1000000};
  return o;
}

void datamunge_algorithms_StoneRun_free(datamunge_algorithms_StoneRun* r) {
  if (!r) return;
  datamunge_free(r->x);
  datamunge_free(r->Lw);
  datamunge_free(r->Ls);
  datamunge_free(r->Lp);
  datamunge_free(r->Ue);
  datamunge_free(r->Un);
  datamunge_free(r->factors);
  datamunge_free(r->history);
  datamunge_free(r->history_x);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_StoneGrid_free(datamunge_algorithms_StoneGrid* g) {
  if (!g) return;
  datamunge_free(g->Ap);
  datamunge_free(g->Aw);
  datamunge_free(g->Ae);
  datamunge_free(g->As);
  datamunge_free(g->An);
  datamunge_free(g->b);
  datamunge_free(g->known);
  memset(g, 0, sizeof *g);
}

static double* zeros(size_t n) { return (double*)datamunge_calloc(n ? n : 1, sizeof(double)); }

static datamunge_status cells(int nx, int ny, size_t cap, size_t* out) {
  size_t x, y;
  *out = 0;
  if (nx < 0 || ny < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SIP: dimensions");
  x = (size_t)nx;
  y = (size_t)ny;
  if (y && x > SIZE_MAX / y) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SIP: cells capacity");
  if (cap && x * y > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SIP: cells policy");
  *out = x * y;
  return DATAMUNGE_OK;
}

typedef struct Ctx {
  const datamunge_algorithms_StoneOptions* o;
  size_t visits, retained;
} Ctx;

#define FINITE(dst, expr)                                                     \
  do {                                                                        \
    double finite_v_ = (expr);                                                \
    if (!isfinite(finite_v_)) {                                               \
      st = datamunge_error(DATAMUNGE_OVERFLOW, "SIP: arithmetic range");      \
      goto done;                                                              \
    }                                                                         \
    dst = finite_v_;                                                          \
  } while (0)

static datamunge_status count(Ctx* c, size_t* counter) {
  if (*counter == SIZE_MAX || c->visits == SIZE_MAX || (c->o->max_grid_visits && c->visits >= c->o->max_grid_visits))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SIP: actual grid visits");
  ++*counter;
  ++c->visits;
  return DATAMUNGE_OK;
}

static datamunge_status keep(Ctx* c, size_t amount) {
  if (amount > SIZE_MAX - c->retained) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SIP: history capacity");
  c->retained += amount;
  if (c->o->max_history_values && c->retained > c->o->max_history_values)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SIP: history");
  return DATAMUNGE_OK;
}

#define COUNT(counter)                                                   \
  do {                                                                   \
    if ((st = count(&ctx, &(counter))) != DATAMUNGE_OK) goto done;       \
  } while (0)

static datamunge_status norm(const datamunge_algorithms_StoneGridView* g, size_t nx, size_t ny,
                             datamunge_algorithms_StoneRun* r, Ctx* cp, double* residual, double* out) {
  datamunge_status st = DATAMUNGE_OK;
  Ctx ctx = *cp;
  double value = 0;
  size_t i, j;
  for (j = 0; j < ny; ++j)
    for (i = 0; i < nx; ++i) {
      size_t p = j * nx + i;
      double ax = g->Ap[p] * r->x[p];
      COUNT(r->residual_products);
      if (i) {
        ax += g->Aw[p] * r->x[p - 1];
        COUNT(r->residual_products);
      }
      if (i + 1 < nx) {
        ax += g->Ae[p] * r->x[p + 1];
        COUNT(r->residual_products);
      }
      if (j) {
        ax += g->As[p] * r->x[p - nx];
        COUNT(r->residual_products);
      }
      if (j + 1 < ny) {
        ax += g->An[p] * r->x[p + nx];
        COUNT(r->residual_products);
      }
      FINITE(residual[p], g->b[p] - ax);
      FINITE(value, hypot(value, residual[p]));
    }
  *out = value;
done:
  *cp = ctx;
  return st;
}

static datamunge_status record(datamunge_algorithms_StoneRun* r, Ctx* c, size_t n, size_t* cap) {
  datamunge_algorithms_StoneIteration it;
  if (n == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SIP: iterate capacity");
  DATAMUNGE_TRY(keep(c, n + 1));
  if (r->history_count == *cap) {
    size_t new_cap = *cap ? 2 * *cap : 8;
    datamunge_algorithms_StoneIteration* h;
    double* xs;
    h = (datamunge_algorithms_StoneIteration*)datamunge_realloc(r->history, new_cap * sizeof *h);
    if (!h) return datamunge_error(DATAMUNGE_NO_MEMORY, "SIP: out of memory");
    r->history = h;
    xs = (double*)datamunge_realloc(r->history_x, (new_cap * n != 0 ? new_cap * n : 1) * sizeof(double));
    if (!xs) return datamunge_error(DATAMUNGE_NO_MEMORY, "SIP: out of memory");
    r->history_x = xs;
    *cap = new_cap;
  }
  it.iteration = r->iterations;
  it.residual = r->residual;
  it.x = NULL; /* fixed up once the storage stops moving */
  if (n) memcpy(r->history_x + r->history_count * n, r->x, n * sizeof(double));
  r->history[r->history_count++] = it;
  return DATAMUNGE_OK;
}

static datamunge_status run(const datamunge_algorithms_StoneGridView* g, const datamunge_algorithms_StoneOptions* options,
                            int capture, datamunge_algorithms_StoneRun* out) {
  datamunge_algorithms_StoneOptions o = options ? *options : datamunge_algorithms_StoneOptions_default();
  datamunge_algorithms_StoneRun r;
  datamunge_status st = DATAMUNGE_OK;
  Ctx ctx;
  size_t n, nx, ny, i, j, p, hist_cap = 0;
  double *residual = NULL, *rho = NULL, *delta = NULL;
  int iteration, v;
  const double* vecs[6];
  size_t sizes[6];
  memset(&r, 0, sizeof r);
  memset(out, 0, sizeof *out);
  ctx.o = &o;
  ctx.visits = ctx.retained = 0;
  if (!isfinite(o.alpha) || o.alpha < 0 || o.alpha >= 1 || o.max_iterations < 0 || !isfinite(o.tolerance) ||
      o.tolerance < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SIP: controls");
  DATAMUNGE_TRY(cells(g->nx, g->ny, o.max_cells, &n));
  nx = (size_t)g->nx;
  ny = (size_t)g->ny;
  vecs[0] = g->Ap; sizes[0] = g->Ap_size;
  vecs[1] = g->Aw; sizes[1] = g->Aw_size;
  vecs[2] = g->Ae; sizes[2] = g->Ae_size;
  vecs[3] = g->As; sizes[3] = g->As_size;
  vecs[4] = g->An; sizes[4] = g->An_size;
  vecs[5] = g->b;  sizes[5] = g->b_size;
  for (v = 0; v < 6; ++v) {
    if (sizes[v] != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SIP: complete vectors");
    for (i = 0; i < n; ++i)
      if (!isfinite(vecs[v][i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SIP: finite input");
  }
  for (j = 0; j < ny; ++j)
    for (i = 0; i < nx; ++i) {
      p = j * nx + i;
      if ((!i && g->Aw[p] != 0) || (i + 1 == nx && g->Ae[p] != 0) || (!j && g->As[p] != 0) ||
          (j + 1 == ny && g->An[p] != 0))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SIP: boundary coefficients");
    }
  r.n = n;
  r.x = zeros(n);
  r.Lw = zeros(n);
  r.Ls = zeros(n);
  r.Lp = zeros(n);
  r.Ue = zeros(n);
  r.Un = zeros(n);
  residual = zeros(n);
  rho = zeros(n);
  delta = zeros(n);
  if (capture) r.factors = (datamunge_algorithms_StoneFactorStep*)datamunge_alloc((n ? n : 1) * sizeof *r.factors);
  if (!r.x || !r.Lw || !r.Ls || !r.Lp || !r.Ue || !r.Un || !residual || !rho || !delta || (capture && !r.factors)) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "SIP: out of memory");
    goto done;
  }
  for (j = 0; j < ny; ++j)
    for (i = 0; i < nx; ++i) {
      double unw, uew, ues, uns, dw, ds, p1, p2;
      p = j * nx + i;
      unw = i ? r.Un[p - 1] : 0;
      uew = i ? r.Ue[p - 1] : 0;
      ues = j ? r.Ue[p - nx] : 0;
      uns = j ? r.Un[p - nx] : 0;
      FINITE(dw, 1 + o.alpha * unw);
      FINITE(ds, 1 + o.alpha * ues);
      if (dw == 0 || ds == 0) {
        st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "SIP: factor denominator");
        goto done;
      }
      if (i) FINITE(r.Lw[p], g->Aw[p] / dw);
      else r.Lw[p] = 0;
      if (j) FINITE(r.Ls[p], g->As[p] / ds);
      else r.Ls[p] = 0;
      FINITE(p1, o.alpha * r.Lw[p] * unw);
      FINITE(p2, o.alpha * r.Ls[p] * ues);
      FINITE(r.Lp[p], g->Ap[p] + p1 + p2 - r.Lw[p] * uew - r.Ls[p] * uns);
      if (r.Lp[p] == 0) {
        st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "SIP: zero incomplete pivot");
        goto done;
      }
      FINITE(r.Ue[p], (g->Ae[p] - p1) / r.Lp[p]);
      FINITE(r.Un[p], (g->An[p] - p2) / r.Lp[p]);
      COUNT(r.factorized_cells);
      if (capture) {
        datamunge_algorithms_StoneFactorStep f;
        if ((st = keep(&ctx, 5)) != DATAMUNGE_OK) goto done;
        f.index = p;
        f.west_denominator = dw;
        f.south_denominator = ds;
        f.first_fill = p1;
        f.second_fill = p2;
        r.factors[r.factor_count++] = f;
      }
    }
  if ((st = norm(g, nx, ny, &r, &ctx, residual, &r.residual)) != DATAMUNGE_OK) goto done;
  r.initial_residual = r.residual;
  r.converged = r.residual <= o.tolerance;
  if (capture && (st = record(&r, &ctx, n, &hist_cap)) != DATAMUNGE_OK) goto done;
  for (iteration = 0; iteration < o.max_iterations && !r.converged; ++iteration) {
    for (j = 0; j < ny; ++j)
      for (i = 0; i < nx; ++i) {
        double val;
        p = j * nx + i;
        val = residual[p];
        if (i) val -= r.Lw[p] * rho[p - 1];
        if (j) val -= r.Ls[p] * rho[p - nx];
        FINITE(rho[p], val / r.Lp[p]);
        COUNT(r.triangular_cells);
      }
    for (j = ny; j > 0; --j)
      for (i = nx; i > 0; --i) {
        double val;
        p = (j - 1) * nx + i - 1;
        val = rho[p];
        if (i < nx) val -= r.Ue[p] * delta[p + 1];
        if (j < ny) val -= r.Un[p] * delta[p + nx];
        FINITE(delta[p], val);
        COUNT(r.triangular_cells);
      }
    for (p = 0; p < n; ++p) {
      FINITE(r.x[p], r.x[p] + delta[p]);
      COUNT(r.correction_assignments);
    }
    r.iterations = iteration + 1;
    if ((st = norm(g, nx, ny, &r, &ctx, residual, &r.residual)) != DATAMUNGE_OK) goto done;
    r.converged = r.residual <= o.tolerance;
    if (capture && (st = record(&r, &ctx, n, &hist_cap)) != DATAMUNGE_OK) goto done;
  }
  for (p = 0; p < r.history_count; ++p) r.history[p].x = r.history_x + p * n;
done:
  datamunge_free(residual);
  datamunge_free(rho);
  datamunge_free(delta);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_StoneRun_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_stone_sip_run(const datamunge_algorithms_StoneGridView* grid,
                                                    const datamunge_algorithms_StoneOptions* options,
                                                    datamunge_algorithms_StoneRun* out) {
  return run(grid, options, 0, out);
}

datamunge_status datamunge_algorithms_stone_sip_trace(const datamunge_algorithms_StoneGridView* grid,
                                                      const datamunge_algorithms_StoneOptions* options,
                                                      datamunge_algorithms_StoneRun* out) {
  return run(grid, options, 1, out);
}

datamunge_status datamunge_algorithms_stone_poisson_example(int nx, int ny, uint32_t seed,
                                                            datamunge_algorithms_StoneGrid* out) {
  datamunge_algorithms_StoneGrid g;
  datamunge_random_MersenneTwister32* engine;
  datamunge_random_Source source;
  size_t n, p;
  int i, j;
  memset(out, 0, sizeof *out);
  memset(&g, 0, sizeof g);
  if (nx < 1 || ny < 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SIP: fixture dimensions");
  DATAMUNGE_TRY(cells(nx, ny, 1000000, &n));
  g.nx = nx;
  g.ny = ny;
  g.n = n;
  g.Ap = zeros(n);
  g.Aw = zeros(n);
  g.Ae = zeros(n);
  g.As = zeros(n);
  g.An = zeros(n);
  g.b = zeros(n);
  g.known = zeros(n);
  engine = (datamunge_random_MersenneTwister32*)datamunge_alloc(sizeof *engine);
  if (!g.Ap || !g.Aw || !g.Ae || !g.As || !g.An || !g.b || !g.known || !engine) {
    datamunge_free(engine);
    datamunge_algorithms_StoneGrid_free(&g);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "SIP: out of memory");
  }
  for (p = 0; p < n; ++p) g.Ap[p] = 4;
  for (j = 0; j < ny; ++j)
    for (i = 0; i < nx; ++i) {
      p = (size_t)j * (size_t)nx + (size_t)i;
      if (i) g.Aw[p] = -1;
      if (i + 1 < nx) g.Ae[p] = -1;
      if (j) g.As[p] = -1;
      if (j + 1 < ny) g.An[p] = -1;
    }
  datamunge_random_MersenneTwister32_seed(engine, seed);
  source = datamunge_random_MersenneTwister32_source(engine);
  for (p = 0; p < n; ++p) datamunge_random_uniform(&source, -1, 1, &g.known[p]);
  datamunge_free(engine);
  for (j = 0; j < ny; ++j)
    for (i = 0; i < nx; ++i) {
      double value;
      p = (size_t)j * (size_t)nx + (size_t)i;
      value = g.Ap[p] * g.known[p];
      if (i) value += g.Aw[p] * g.known[p - 1];
      if (i + 1 < nx) value += g.Ae[p] * g.known[p + 1];
      if (j) value += g.As[p] * g.known[p - (size_t)nx];
      if (j + 1 < ny) value += g.An[p] * g.known[p + (size_t)nx];
      g.b[p] = value;
    }
  *out = g;
  return DATAMUNGE_OK;
}
