/** @file frank_wolfe.c
 *  @brief Frank-Wolfe kernel with an explicit active set, the standard oracles, and the
 *         Gaussian-location NPMLE and EM fits.
 */
#include <datamunge/algorithms/frank_wolfe.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define FW_PI 3.14159265358979323846

static datamunge_status fw_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "frank_wolfe: out of memory"); }

/** @brief Ensures room for @p need elements of @p size bytes in *arr (amortized doubling). */
static datamunge_status fw_reserve(void** arr, size_t* cap, size_t need, size_t size) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t next = *cap ? *cap * 2 : 16;
  if (next < need) next = need;
  void* p = datamunge_realloc(*arr, (next * size) != 0 ? next * size : 1);
  if (!p) return fw_oom();
  *arr = p;
  *cap = next;
  return DATAMUNGE_OK;
}

static double fw_dot(const double* a, const double* b, size_t n) {
  double s = 0;
  for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}

datamunge_algorithms_FrankWolfeOptions datamunge_algorithms_frank_wolfe_default_options(void) {
  datamunge_algorithms_FrankWolfeOptions o;
  o.max_iter = 1000;
  o.tolerance = 0.0;
  o.variant = DATAMUNGE_ALGORITHMS_FRANK_WOLFE_VANILLA;
  o.step = DATAMUNGE_ALGORITHMS_FRANK_WOLFE_STANDARD;
  o.lipschitz = 0.0;
  o.line_search_iters = 60;
  o.record_path = false;
  return o;
}

void datamunge_algorithms_FrankWolfeResult_free(datamunge_algorithms_FrankWolfeResult* r) {
  if (!r) return;
  datamunge_free(r->x);
  datamunge_free(r->objective);
  datamunge_free(r->gap);
  datamunge_free(r->step_size);
  datamunge_free(r->moves);
  datamunge_free(r->active_atoms);
  datamunge_free(r->path);
  datamunge_free(r->atoms);
  datamunge_free(r->weights);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_MixingWeightsFit_free(datamunge_algorithms_MixingWeightsFit* fit) {
  if (!fit) return;
  datamunge_free(fit->grid);
  datamunge_free(fit->weights);
  datamunge_free(fit->objective);
  datamunge_free(fit->gap);
  datamunge_free(fit->support);
  memset(fit, 0, sizeof *fit);
}

/** @brief Growable state of one run. */
typedef struct fw_state {
  datamunge_algorithms_FrankWolfeResult* r;
  size_t n;
  size_t cap_obj, cap_gap, cap_step, cap_moves, cap_active, cap_path, cap_atoms, cap_weights;
} fw_state;

static datamunge_status fw_push_path(fw_state* s) {
  DATAMUNGE_TRY(fw_reserve((void**)&s->r->path, &s->cap_path, (s->r->path_count + 1) * s->n, sizeof(double)));
  if (s->n) memcpy(s->r->path + s->r->path_count * s->n, s->r->x, s->n * sizeof(double));
  ++s->r->path_count;
  return DATAMUNGE_OK;
}

static datamunge_status fw_atoms_reserve(fw_state* s, size_t count) {
  DATAMUNGE_TRY(fw_reserve((void**)&s->r->atoms, &s->cap_atoms, count * s->n, sizeof(double)));
  return fw_reserve((void**)&s->r->weights, &s->cap_weights, count, sizeof(double));
}

/** @brief Index of @p atom in the active set (element-wise ==), or -1. */
static long fw_find(const fw_state* s, const double* atom) {
  for (size_t a = 0; a < s->r->atom_count; ++a) {
    const double* v = s->r->atoms + a * s->n;
    bool same = true;
    for (size_t i = 0; i < s->n && same; ++i) same = v[i] == atom[i];
    if (same) return (long)a;
  }
  return -1;
}

static datamunge_status fw_add_to(fw_state* s, const double* atom, double w) {
  const long j = fw_find(s, atom);
  if (j >= 0) {
    s->r->weights[j] += w;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(fw_atoms_reserve(s, s->r->atom_count + 1));
  if (s->n) memcpy(s->r->atoms + s->r->atom_count * s->n, atom, s->n * sizeof(double));
  s->r->weights[s->r->atom_count++] = w;
  return DATAMUNGE_OK;
}

static void fw_drop(fw_state* s, size_t j) {
  datamunge_algorithms_FrankWolfeResult* r = s->r;
  if (s->n)
    memmove(r->atoms + j * s->n, r->atoms + (j + 1) * s->n, (r->atom_count - j - 1) * s->n * sizeof(double));
  memmove(r->weights + j, r->weights + j + 1, (r->atom_count - j - 1) * sizeof(double));
  --r->atom_count;
}

typedef struct fw_scratch {
  double *g, *s, *d_fw, *d, *d_a, *y, *g2;
} fw_scratch;

static datamunge_status fw_loop(datamunge_algorithms_FrankWolfeObjective f, datamunge_algorithms_FrankWolfeGradient grad,
                                datamunge_algorithms_FrankWolfeOracle lmo, void* ctx,
                                const datamunge_algorithms_FrankWolfeOptions* o, fw_state* st, fw_scratch* w) {
  datamunge_algorithms_FrankWolfeResult* r = st->r;
  const size_t n = st->n;
  double* x = r->x;
  for (int k = 0;; ++k) {
    double fx = 0;
    DATAMUNGE_TRY(f(ctx, x, n, &fx));
    DATAMUNGE_TRY(fw_reserve((void**)&r->objective, &st->cap_obj, r->record_count + 1, sizeof(double)));
    r->objective[r->record_count] = fx;
    DATAMUNGE_TRY(grad(ctx, x, n, w->g));
    DATAMUNGE_TRY(lmo(ctx, w->g, n, w->s));
    for (size_t i = 0; i < n; ++i) w->d_fw[i] = w->s[i] - x[i];
    const double gap = -fw_dot(w->g, w->d_fw, n);
    DATAMUNGE_TRY(fw_reserve((void**)&r->gap, &st->cap_gap, r->record_count + 1, sizeof(double)));
    r->gap[r->record_count++] = gap;
    if (gap <= o->tolerance) {
      r->converged = true;
      break;
    }
    if (k >= o->max_iter) break;

    long away = -1;
    if (o->variant != DATAMUNGE_ALGORITHMS_FRANK_WOLFE_VANILLA) {
      double worst = -(double)INFINITY;
      for (size_t a = 0; a < r->atom_count; ++a) {
        const double v = fw_dot(w->g, r->atoms + a * n, n);
        if (v > worst) worst = v, away = (long)a;
      }
      if (away < 0) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "frank_wolfe: no active vertex to move away from");
    }

    if (n) memcpy(w->d, w->d_fw, n * sizeof(double));
    double gamma_max = 1.0;
    datamunge_algorithms_FrankWolfeMove move = DATAMUNGE_ALGORITHMS_FRANK_WOLFE_MOVE_FORWARD;
    if (o->variant == DATAMUNGE_ALGORITHMS_FRANK_WOLFE_AWAY_STEP) {
      const double alpha = r->weights[away];
      const double* va = r->atoms + (size_t)away * n;
      for (size_t i = 0; i < n; ++i) w->d_a[i] = x[i] - va[i];
      if (-fw_dot(w->g, w->d_a, n) > gap && alpha < 1.0) {
        if (n) memcpy(w->d, w->d_a, n * sizeof(double));
        gamma_max = alpha / (1.0 - alpha);
        move = DATAMUNGE_ALGORITHMS_FRANK_WOLFE_MOVE_AWAY;
      }
    } else if (o->variant == DATAMUNGE_ALGORITHMS_FRANK_WOLFE_PAIRWISE) {
      const double* va = r->atoms + (size_t)away * n;
      for (size_t i = 0; i < n; ++i) w->d[i] = w->s[i] - va[i];
      gamma_max = r->weights[away];
      move = DATAMUNGE_ALGORITHMS_FRANK_WOLFE_MOVE_PAIRWISE;
    }

    double gamma = 0;
    if (o->step == DATAMUNGE_ALGORITHMS_FRANK_WOLFE_STANDARD) {
      gamma = 2.0 / (k + 2.0);
    } else {
      const double slope = -fw_dot(w->g, w->d, n), dd = fw_dot(w->d, w->d, n);
      if (dd > 0 && slope > 0) {
        if (o->step == DATAMUNGE_ALGORITHMS_FRANK_WOLFE_SHORT_STEP) {
          const double q = slope / (o->lipschitz * dd);
          gamma = q < gamma_max ? q : gamma_max;
        } else {
#define FW_SLOPE_AT(t, out)                                         \
  do {                                                              \
    for (size_t i_ = 0; i_ < n; ++i_) w->y[i_] = x[i_] + (t) * w->d[i_]; \
    DATAMUNGE_TRY(grad(ctx, w->y, n, w->g2));                       \
    (out) = fw_dot(w->g2, w->d, n);                                 \
  } while (0)
          double s_hi = 0;
          FW_SLOPE_AT(gamma_max, s_hi);
          if (s_hi <= 0) {
            gamma = gamma_max;
          } else {
            double lo = 0, hi = gamma_max, s_lo = -slope;
            int side = 0;
            gamma = hi;
            for (int it = 0; it < o->line_search_iters; ++it) {
              double t = (lo * s_hi - hi * s_lo) / (s_hi - s_lo);
              if (!(t > lo && t < hi)) t = (lo + hi) / 2;
              double stv = 0;
              FW_SLOPE_AT(t, stv);
              const bool still = t == gamma;
              gamma = t;
              if (fabs(stv) <= 1e-13 * slope || still || hi - lo <= 4 * DBL_EPSILON * gamma_max) break;
              if (stv < 0) {
                lo = t, s_lo = stv;
                if (side == -1) s_hi /= 2;
                side = -1;
              } else {
                hi = t, s_hi = stv;
                if (side == 1) s_lo /= 2;
                side = 1;
              }
            }
          }
#undef FW_SLOPE_AT
        }
      }
    }

    for (size_t i = 0; i < n; ++i) x[i] += gamma * w->d[i];
    if (move == DATAMUNGE_ALGORITHMS_FRANK_WOLFE_MOVE_FORWARD) {
      if (gamma >= 1.0) {
        DATAMUNGE_TRY(fw_atoms_reserve(st, 1));
        if (n) memcpy(r->atoms, w->s, n * sizeof(double));
        r->weights[0] = 1.0;
        r->atom_count = 1;
      } else {
        for (size_t a = 0; a < r->atom_count; ++a) r->weights[a] *= 1.0 - gamma;
        DATAMUNGE_TRY(fw_add_to(st, w->s, gamma));
      }
    } else if (move == DATAMUNGE_ALGORITHMS_FRANK_WOLFE_MOVE_AWAY) {
      for (size_t a = 0; a < r->atom_count; ++a) r->weights[a] *= 1.0 + gamma;
      r->weights[away] -= gamma;
      if (gamma >= gamma_max) {
        fw_drop(st, (size_t)away);
        move = DATAMUNGE_ALGORITHMS_FRANK_WOLFE_MOVE_DROP;
      }
    } else {
      r->weights[away] -= gamma;
      DATAMUNGE_TRY(fw_add_to(st, w->s, gamma));
      if (gamma >= gamma_max) {
        fw_drop(st, (size_t)away);
        move = DATAMUNGE_ALGORITHMS_FRANK_WOLFE_MOVE_DROP;
      }
    }
    const size_t steps = (size_t)r->iterations + 1;
    DATAMUNGE_TRY(fw_reserve((void**)&r->step_size, &st->cap_step, steps, sizeof *r->step_size));
    DATAMUNGE_TRY(fw_reserve((void**)&r->moves, &st->cap_moves, steps, sizeof *r->moves));
    DATAMUNGE_TRY(fw_reserve((void**)&r->active_atoms, &st->cap_active, steps, sizeof *r->active_atoms));
    r->step_size[r->iterations] = gamma;
    r->moves[r->iterations] = move;
    r->active_atoms[r->iterations] = (int)r->atom_count;
    if (o->record_path) DATAMUNGE_TRY(fw_push_path(st));
    ++r->iterations;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_frank_wolfe(datamunge_algorithms_FrankWolfeObjective f,
                                                  datamunge_algorithms_FrankWolfeGradient grad,
                                                  datamunge_algorithms_FrankWolfeOracle lmo, void* ctx,
                                                  const double* atoms, size_t atom_count, size_t n,
                                                  const double* weights, size_t weight_count,
                                                  const datamunge_algorithms_FrankWolfeOptions* o,
                                                  datamunge_algorithms_FrankWolfeResult* out) {
  if (atom_count == 0 || atom_count != weight_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "frank_wolfe: need as many weights as starting atoms");
  if (o->step == DATAMUNGE_ALGORITHMS_FRANK_WOLFE_STANDARD && o->variant != DATAMUNGE_ALGORITHMS_FRANK_WOLFE_VANILLA)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "frank_wolfe: away-step and pairwise variants need ShortStep or LineSearch");
  if (o->step == DATAMUNGE_ALGORITHMS_FRANK_WOLFE_SHORT_STEP && !(o->lipschitz > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "frank_wolfe: ShortStep needs a positive lipschitz constant");

  datamunge_algorithms_FrankWolfeResult r;
  memset(&r, 0, sizeof r);
  fw_state st;
  memset(&st, 0, sizeof st);
  st.r = &r;
  st.n = n;
  r.n = n;
  fw_scratch w;
  memset(&w, 0, sizeof w);
  double* block = (double*)datamunge_calloc(n ? 8 * n : 1, sizeof(double));
  datamunge_status status = DATAMUNGE_OK;
  if (!block) return fw_oom();
  r.x = (double*)datamunge_calloc(n ? n : 1, sizeof(double));
  if (!r.x || fw_atoms_reserve(&st, atom_count) != DATAMUNGE_OK) {
    status = fw_oom();
    goto done;
  }
  w.g = block;
  w.s = block + n;
  w.d_fw = block + 2 * n;
  w.d = block + 3 * n;
  w.d_a = block + 4 * n;
  w.y = block + 5 * n;
  w.g2 = block + 6 * n;
  for (size_t a = 0; a < atom_count; ++a)
    for (size_t i = 0; i < n; ++i) r.x[i] += weights[a] * atoms[a * n + i];
  if (n) memcpy(r.atoms, atoms, atom_count * n * sizeof(double));
  memcpy(r.weights, weights, atom_count * sizeof(double));
  r.atom_count = atom_count;
  if (o->record_path) {
    status = fw_push_path(&st);
    if (status != DATAMUNGE_OK) goto done;
  }
  status = fw_loop(f, grad, lmo, ctx, o, &st, &w);
done:
  datamunge_free(block);
  if (status != DATAMUNGE_OK) {
    datamunge_algorithms_FrankWolfeResult_free(&r);
    return status;
  }
  *out = r;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_simplex_lmo(const double* g, size_t n, double* out) {
  size_t best = 0;
  for (size_t i = 1; i < n; ++i)
    if (g[i] < g[best]) best = i;
  for (size_t i = 0; i < n; ++i) out[i] = 0.0;
  if (n) out[best] = 1.0;
}

void datamunge_algorithms_l1_ball_lmo(const double* g, size_t n, double radius, double* out) {
  size_t best = 0;
  for (size_t i = 1; i < n; ++i)
    if (fabs(g[i]) > fabs(g[best])) best = i;
  for (size_t i = 0; i < n; ++i) out[i] = 0.0;
  if (n) out[best] = g[best] > 0 ? -radius : radius;
}

datamunge_status datamunge_algorithms_vertex_lmo(const double* g, size_t n, const double* const* vertices,
                                                 size_t count, size_t* best) {
  if (!count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "vertex_lmo: no vertices");
  size_t b = 0;
  double bv = fw_dot(g, vertices[0], n);
  for (size_t i = 1; i < count; ++i) {
    const double v = fw_dot(g, vertices[i], n);
    if (v < bv) bv = v, b = i;
  }
  *best = b;
  return DATAMUNGE_OK;
}

/* ---- Gaussian-location mixing weights ---- */

/** @brief Density matrix phi[i][j] (data_count x grid_count) and scratch mixture m. */
typedef struct mix_problem {
  double* phi;
  double* m;
  size_t rows, cols;
} mix_problem;

static datamunge_status mix_density(const double* data, size_t nd, const double* grid, size_t ng, double sigma,
                                    mix_problem* p) {
  if (!nd || !ng) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gaussian mixing weights: empty data or grid");
  if (!(sigma > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gaussian mixing weights: sigma must be positive");
  if (ng > SIZE_MAX / sizeof(double) / nd) return fw_oom();
  const double c = 1.0 / (sigma * sqrt(2 * FW_PI));
  p->rows = nd;
  p->cols = ng;
  p->phi = (double*)datamunge_alloc(nd * ng * sizeof(double));
  p->m = (double*)datamunge_alloc(nd * sizeof(double));
  if (!p->phi || !p->m) {
    datamunge_free(p->phi);
    datamunge_free(p->m);
    return fw_oom();
  }
  for (size_t i = 0; i < nd; ++i)
    for (size_t j = 0; j < ng; ++j) {
      const double z = (data[i] - grid[j]) / sigma;
      p->phi[i * ng + j] = c * exp(-0.5 * z * z);
    }
  return DATAMUNGE_OK;
}

static void mix_free(mix_problem* p) {
  datamunge_free(p->phi);
  datamunge_free(p->m);
}

static void mix_mixture(const mix_problem* p, const double* w) {
  for (size_t i = 0; i < p->rows; ++i) {
    p->m[i] = 0.0;
    for (size_t j = 0; j < p->cols; ++j) p->m[i] += w[j] * p->phi[i * p->cols + j];
  }
}

static double mix_mean_nll(const mix_problem* p) {
  double s = 0;
  for (size_t i = 0; i < p->rows; ++i) s -= log(p->m[i]);
  return s / (double)p->rows;
}

static void mix_lindsay(const mix_problem* p, double* d) {
  for (size_t j = 0; j < p->cols; ++j) d[j] = 0.0;
  for (size_t i = 0; i < p->rows; ++i)
    for (size_t j = 0; j < p->cols; ++j) d[j] += p->phi[i * p->cols + j] / p->m[i];
  for (size_t j = 0; j < p->cols; ++j) d[j] /= (double)p->rows;
}

static datamunge_status mix_f(void* ctx, const double* w, size_t n, double* out) {
  (void)n;
  const mix_problem* p = (const mix_problem*)ctx;
  mix_mixture(p, w);
  for (size_t i = 0; i < p->rows; ++i)
    if (!(p->m[i] > 0)) {
      *out = (double)INFINITY;
      return DATAMUNGE_OK;
    }
  *out = mix_mean_nll(p);
  return DATAMUNGE_OK;
}

static datamunge_status mix_grad(void* ctx, const double* w, size_t n, double* out) {
  const mix_problem* p = (const mix_problem*)ctx;
  mix_mixture(p, w);
  mix_lindsay(p, out);
  for (size_t j = 0; j < n; ++j) out[j] = -out[j];
  return DATAMUNGE_OK;
}

static datamunge_status mix_simplex(void* ctx, const double* g, size_t n, double* out) {
  (void)ctx;
  datamunge_algorithms_simplex_lmo(g, n, out);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_gaussian_location_npmle(const double* data, size_t nd, const double* grid,
                                                              size_t ng, double sigma,
                                                              const datamunge_algorithms_FrankWolfeOptions* options,
                                                              datamunge_algorithms_MixingWeightsFit* out) {
  mix_problem p;
  DATAMUNGE_TRY(mix_density(data, nd, grid, ng, sigma, &p));
  datamunge_algorithms_FrankWolfeResult r;
  memset(&r, 0, sizeof r);
  datamunge_algorithms_MixingWeightsFit fit;
  memset(&fit, 0, sizeof fit);
  datamunge_status status = DATAMUNGE_OK;
  double* atoms = NULL;
  double* weights = NULL;
  if (ng > SIZE_MAX / sizeof(double) / ng) {
    status = fw_oom();
    goto done;
  }
  atoms = (double*)datamunge_calloc(ng * ng, sizeof(double));
  weights = (double*)datamunge_alloc(ng * sizeof(double));
  if (!atoms || !weights) {
    status = fw_oom();
    goto done;
  }
  for (size_t j = 0; j < ng; ++j) {
    atoms[j * ng + j] = 1.0;
    weights[j] = 1.0 / (double)ng;
  }
  status = datamunge_algorithms_frank_wolfe(mix_f, mix_grad, mix_simplex, &p, atoms, ng, ng, weights, ng, options, &r);
  if (status != DATAMUNGE_OK) goto done;
  fit.grid_count = ng;
  fit.record_count = r.record_count;
  fit.grid = (double*)datamunge_alloc(ng * sizeof(double));
  fit.support = (int*)datamunge_alloc(r.record_count * sizeof(int));
  if (!fit.grid || !fit.support) {
    status = fw_oom();
    goto done;
  }
  memcpy(fit.grid, grid, ng * sizeof(double));
  fit.weights = r.x;
  r.x = NULL;
  fit.objective = r.objective;
  r.objective = NULL;
  fit.gap = r.gap;
  r.gap = NULL;
  fit.iterations = r.iterations;
  fit.converged = r.converged;
  fit.log_likelihood = -fit.objective[fit.record_count - 1] * (double)nd;
  fit.support[0] = (int)ng;
  for (int k = 0; k < r.iterations; ++k) fit.support[k + 1] = r.active_atoms[k];
done:
  datamunge_free(atoms);
  datamunge_free(weights);
  datamunge_algorithms_FrankWolfeResult_free(&r);
  mix_free(&p);
  if (status != DATAMUNGE_OK) {
    datamunge_algorithms_MixingWeightsFit_free(&fit);
    return status;
  }
  *out = fit;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_gaussian_location_em(const double* data, size_t nd, const double* grid, size_t ng,
                                                           double sigma, int max_iter, double tolerance,
                                                           datamunge_algorithms_MixingWeightsFit* out) {
  mix_problem p;
  DATAMUNGE_TRY(mix_density(data, nd, grid, ng, sigma, &p));
  datamunge_algorithms_MixingWeightsFit fit;
  memset(&fit, 0, sizeof fit);
  size_t cap_obj = 0, cap_gap = 0, cap_sup = 0;
  datamunge_status status = DATAMUNGE_OK;
  double* d = (double*)datamunge_alloc(ng * sizeof(double));
  fit.grid_count = ng;
  fit.grid = (double*)datamunge_alloc(ng * sizeof(double));
  fit.weights = (double*)datamunge_alloc(ng * sizeof(double));
  if (!d || !fit.grid || !fit.weights) {
    status = fw_oom();
    goto done;
  }
  memcpy(fit.grid, grid, ng * sizeof(double));
  double* w = fit.weights;
  for (size_t j = 0; j < ng; ++j) w[j] = 1.0 / (double)ng;
  for (int k = 0;; ++k) {
    mix_mixture(&p, w);
    mix_lindsay(&p, d);
    const size_t at = fit.record_count;
    if ((status = fw_reserve((void**)&fit.objective, &cap_obj, at + 1, sizeof(double))) != DATAMUNGE_OK ||
        (status = fw_reserve((void**)&fit.gap, &cap_gap, at + 1, sizeof(double))) != DATAMUNGE_OK ||
        (status = fw_reserve((void**)&fit.support, &cap_sup, at + 1, sizeof(int))) != DATAMUNGE_OK)
      goto done;
    fit.objective[at] = mix_mean_nll(&p);
    size_t largest = 0;
    for (size_t j = 1; j < ng; ++j)
      if (d[largest] < d[j]) largest = j;
    fit.gap[at] = d[largest] - 1.0;
    int support = 0;
    for (size_t j = 0; j < ng; ++j) support += w[j] > 1e-8;
    fit.support[at] = support;
    fit.record_count = at + 1;
    if (fit.gap[at] <= tolerance) {
      fit.converged = true;
      break;
    }
    if (k >= max_iter) break;
    for (size_t j = 0; j < ng; ++j) w[j] *= d[j];
    ++fit.iterations;
  }
  fit.log_likelihood = -fit.objective[fit.record_count - 1] * (double)nd;
done:
  datamunge_free(d);
  mix_free(&p);
  if (status != DATAMUNGE_OK) {
    datamunge_algorithms_MixingWeightsFit_free(&fit);
    return status;
  }
  *out = fit;
  return DATAMUNGE_OK;
}
