/** @file d_optimal.c
 *  @brief Information matrices, random starts and Fedorov exchange behind datamunge/stats/d_optimal.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/d_optimal.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "d-optimal design: out of memory");
}

#define AT(m, r, c) (m).data[(ptrdiff_t)(r) * (m).row_stride + (ptrdiff_t)(c) * (m).col_stride]

datamunge_stats_DOptimalOptions datamunge_stats_d_optimal_defaults(void) {
  datamunge_stats_DOptimalOptions o = {20, 1, 10000, 0};
  return o;
}

/** @brief p x p scratch for invert(). */
typedef struct Work {
  size_t p;
  double* info;
  double* inverse;
  double* vals;
  double* vecs;
} Work;

static datamunge_status work_init(Work* w, size_t p) {
  w->p = p;
  w->info = w->inverse = w->vecs = w->vals = NULL;
  if (p > SIZE_MAX / sizeof(double) / p) return no_memory();
  w->info = (double*)datamunge_alloc(p * p * sizeof(double));
  w->inverse = (double*)datamunge_alloc(p * p * sizeof(double));
  w->vecs = (double*)datamunge_alloc(p * p * sizeof(double));
  w->vals = (double*)datamunge_alloc(p * sizeof(double));
  return w->info && w->inverse && w->vecs && w->vals ? DATAMUNGE_OK : no_memory();
}

static void work_free(Work* w) {
  datamunge_free(w->info);
  datamunge_free(w->inverse);
  datamunge_free(w->vecs);
  datamunge_free(w->vals);
}

/** @brief w->info = sum over @p rows of f_r f_r' + ridge I (rows NULL = all rows of f, count of them). */
static void information(datamunge_cmat_f64 f, const size_t* rows, size_t count, double ridge, Work* w) {
  const size_t p = f.cols;
  memset(w->info, 0, p * p * sizeof(double));
  for (size_t i = 0; i < count; ++i) {
    const size_t r = rows ? rows[i] : i;
    for (size_t a = 0; a < p; ++a)
      for (size_t b = 0; b < p; ++b) w->info[a * p + b] += AT(f, r, a) * AT(f, r, b);
  }
  for (size_t a = 0; a < p; ++a) w->info[a * p + a] += ridge;
}

/** @brief w->inverse = pseudo-inverse of w->info over eigenvalues above 1e-10 x the largest. */
static datamunge_status invert(Work* w, size_t* rank, double* log_det) {
  const size_t p = w->p;
  datamunge_cmat_f64 a = {w->info, p, p, (ptrdiff_t)p, 1};
  datamunge_mat_f64 v = {w->vecs, p, p, (ptrdiff_t)p, 1};
  DATAMUNGE_TRY(datamunge_linalg_symmetric_eigen_f64(a, w->vals, v));
  const double top = 0.0 < w->vals[0] ? w->vals[0] : 0.0; /* std::max(0.0, front) */
  memset(w->inverse, 0, p * p * sizeof(double));
  *rank = 0;
  double ld = 0;
  for (size_t k = 0; k < p; ++k) {
    const double l = w->vals[k];
    if (!(top > 0) || l <= 1e-10 * top) continue;
    ++*rank;
    ld += log(l);
    for (size_t x = 0; x < p; ++x)
      for (size_t y = 0; y < p; ++y) w->inverse[x * p + y] += w->vecs[x * p + k] * w->vecs[y * p + k] / l;
  }
  *log_det = *rank == p ? ld : -INFINITY;
  return DATAMUNGE_OK;
}

/** @brief f_i' A f_j. */
static double form(datamunge_cmat_f64 f, const double* a, size_t i, size_t j) {
  const size_t p = f.cols;
  double s = 0;
  for (size_t u = 0; u < p; ++u) {
    double t = 0;
    for (size_t v = 0; v < p; ++v) t += a[u * p + v] * AT(f, j, v);
    s += AT(f, i, u) * t;
  }
  return s;
}

static datamunge_status check(datamunge_cmat_f64 m, const char* what) {
  if (m.rows == 0 || m.cols == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "d-optimal design: empty %s", what);
  for (size_t r = 0; r < m.rows; ++r)
    for (size_t c = 0; c < m.cols; ++c)
      if (!isfinite(AT(m, r, c)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "d-optimal design: nonfinite entry in %s", what);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_design_criteria(datamunge_cmat_f64 design, datamunge_cmat_f64 candidates,
                                                 datamunge_stats_DesignCriteria* c) {
  memset(c, 0, sizeof *c);
  DATAMUNGE_TRY(check(design, "design"));
  DATAMUNGE_TRY(check(candidates, "candidates"));
  if (design.cols != candidates.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "design_criteria: design and candidates need the same columns");
  const size_t n = design.rows, p = design.cols;
  Work w;
  datamunge_status st = work_init(&w, p);
  if (st != DATAMUNGE_OK) goto done;
  c->runs = n;
  c->parameters = p;
  information(design, NULL, n, 0, &w);
  if ((st = invert(&w, &c->rank, &c->log_det)) != DATAMUNGE_OK) goto done;
  c->estimable = c->rank == p;
  if (!c->estimable) {
    c->a_criterion = INFINITY;
    goto done;
  }
  {
    const double nn = (double)n, pp = (double)p;
    c->d_criterion = exp(c->log_det / pp) / nn;
    double trace = 0;
    for (size_t a = 0; a < p; ++a) trace += w.inverse[a * p + a];
    c->a_criterion = nn * trace / pp;
    double worst = 0;
    for (size_t r = 0; r < candidates.rows; ++r) {
      const double v = form(candidates, w.inverse, r, r);
      worst = worst < v ? v : worst; /* std::max(worst, v) */
    }
    c->g_efficiency = pp / (nn * worst);
  }
done:
  work_free(&w);
  if (st != DATAMUNGE_OK) memset(c, 0, sizeof *c);
  return st;
}

static int cmp_size(const void* a, const void* b) {
  const size_t x = *(const size_t*)a, y = *(const size_t*)b;
  return (x > y) - (x < y);
}

datamunge_status datamunge_stats_d_optimal_design(datamunge_cmat_f64 cand, size_t runs,
                                                  const datamunge_stats_DOptimalOptions* o, size_t** rows_out,
                                                  datamunge_stats_DesignCriteria* criteria, size_t* exchanges_out) {
  *rows_out = NULL;
  DATAMUNGE_TRY(check(cand, "candidates"));
  const size_t big_n = cand.rows, p = cand.cols;
  if (runs < p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "d_optimal_design: need at least as many runs as parameters");
  if (!o->allow_repeats && runs > big_n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "d_optimal_design: more runs than candidates without repeats");
  if (o->starts == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "d_optimal_design: need at least one start");
  Work w;
  datamunge_status st = work_init(&w, p);
  size_t *rows = NULL, *best_rows = NULL, *order = NULL;
  int* used = NULL;
  double *dj = NULL, *chosen = NULL;
  if (st != DATAMUNGE_OK) goto done;
  size_t rank = 0;
  double log_det = 0;
  information(cand, NULL, big_n, 0, &w);
  if ((st = invert(&w, &rank, &log_det)) != DATAMUNGE_OK) goto done;
  if (rank < p) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "d_optimal_design: candidate set cannot estimate every parameter");
    goto done;
  }
  if (runs > SIZE_MAX / sizeof(double) / p) {
    st = no_memory();
    goto done;
  }
  rows = (size_t*)datamunge_alloc(runs * sizeof(size_t));
  best_rows = (size_t*)datamunge_alloc(runs * sizeof(size_t));
  order = (size_t*)datamunge_alloc(big_n * sizeof(size_t));
  used = (int*)datamunge_alloc(big_n * sizeof(int));
  dj = (double*)datamunge_alloc(big_n * sizeof(double));
  if (!rows || !best_rows || !order || !used || !dj) {
    st = no_memory();
    goto done;
  }
  double scale = 0;
  for (size_t r = 0; r < big_n; ++r)
    for (size_t c = 0; c < p; ++c) {
      const double v = fabs(AT(cand, r, c));
      scale = scale < v ? v : scale;
    }
  const double ridge = 1e-9 * scale * scale;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  datamunge_random_Source src = datamunge_random_MersenneTwister64_source(&engine);
  int have_best = 0;
  size_t best_exchanges = 0;
  double best_log_det = -INFINITY;
  for (size_t start = 0; start < o->starts; ++start) {
    memset(used, 0, big_n * sizeof(int));
    if (o->allow_repeats) {
      for (size_t i = 0; i < runs; ++i) {
        uint64_t pick = 0;
        if ((st = datamunge_random_uniform_u64(&src, 0, (uint64_t)(big_n - 1), &pick)) != DATAMUNGE_OK) goto done;
        rows[i] = (size_t)pick;
      }
    } else {
      for (size_t i = 0; i < big_n; ++i) order[i] = i;
      for (size_t i = big_n; i > 1; --i) { /* Fisher-Yates (replaces std::ranges::shuffle) */
        uint64_t pick = 0;
        if ((st = datamunge_random_uniform_u64(&src, 0, (uint64_t)(i - 1), &pick)) != DATAMUNGE_OK) goto done;
        const size_t t = order[i - 1];
        order[i - 1] = order[(size_t)pick];
        order[(size_t)pick] = t;
      }
      memcpy(rows, order, runs * sizeof(size_t));
    }
    for (size_t i = 0; i < runs; ++i) ++used[rows[i]];
    information(cand, rows, runs, ridge, &w);
    if ((st = invert(&w, &rank, &log_det)) != DATAMUNGE_OK) goto done;
    size_t exchanges = 0;
    for (; exchanges < o->max_exchanges; ++exchanges) {
      for (size_t j = 0; j < big_n; ++j) dj[j] = form(cand, w.inverse, j, j);
      double gain = 0;
      size_t out = 0, in = 0;
      for (size_t i = 0; i < runs; ++i) {
        const double di = dj[rows[i]];
        for (size_t j = 0; j < big_n; ++j) {
          if (j == rows[i] || (!o->allow_repeats && used[j])) continue;
          const double dij = form(cand, w.inverse, rows[i], j);
          const double delta = dj[j] - di - di * dj[j] + dij * dij;
          if (delta > gain) {
            gain = delta;
            out = i;
            in = j;
          }
        }
      }
      if (gain <= 1e-10) break;
      --used[rows[out]];
      rows[out] = in;
      ++used[in];
      information(cand, rows, runs, ridge, &w);
      if ((st = invert(&w, &rank, &log_det)) != DATAMUNGE_OK) goto done;
    }
    information(cand, rows, runs, 0, &w);
    if ((st = invert(&w, &rank, &log_det)) != DATAMUNGE_OK) goto done;
    if (rank < p) continue;
    if (log_det > best_log_det + 1e-10) {
      best_log_det = log_det;
      memcpy(best_rows, rows, runs * sizeof(size_t));
      best_exchanges = exchanges;
      have_best = 1;
    }
  }
  if (!have_best || runs == 0) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "d_optimal_design: no start reached a nonsingular design");
    goto done;
  }
  qsort(best_rows, runs, sizeof(size_t), cmp_size); /* integer keys: the sorted result is unique */
  chosen = (double*)datamunge_alloc(runs * p * sizeof(double));
  if (!chosen) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < runs; ++i)
    for (size_t c = 0; c < p; ++c) chosen[i * p + c] = AT(cand, best_rows[i], c);
  {
    datamunge_cmat_f64 cv = {chosen, runs, p, (ptrdiff_t)p, 1};
    if ((st = datamunge_stats_design_criteria(cv, cand, criteria)) != DATAMUNGE_OK) goto done;
  }
  *exchanges_out = best_exchanges;
  *rows_out = best_rows;
  best_rows = NULL;
done:
  work_free(&w);
  datamunge_free(rows);
  datamunge_free(best_rows);
  datamunge_free(order);
  datamunge_free(used);
  datamunge_free(dj);
  datamunge_free(chosen);
  return st;
}
