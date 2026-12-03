/** @file minimum_covariance_determinant.c
 *  @brief Exhaustive and FAST-MCD searches for the minimum covariance determinant subset. */
#include <datamunge/stats/minimum_covariance_determinant.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])
#define MCD "minimum covariance determinant: "
#define RETAINED 10

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, MCD "out of memory"); }

static long double* lalloc(size_t count) {
  return (long double*)datamunge_calloc(count ? count : 1, sizeof(long double));
}

static size_t* zalloc(size_t count) { return (size_t*)datamunge_calloc(count ? count : 1, sizeof(size_t)); }

static long double max_l(long double a, long double b) { return a < b ? b : a; }

/* std::midpoint for long double, per the P0811R3 reference algorithm. */
static long double midpoint_l(long double a, long double b) {
  const long double lo = LDBL_MIN * 2, hi = LDBL_MAX / 2;
  const long double abs_a = fabsl(a), abs_b = fabsl(b);
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/* Location and correlation-Cholesky scatter of a subset. */
typedef struct {
  long double *origin, *offset, *deviation, *lower; /* p, p, p, p x p */
  long double log_det;
  int ok; /* Zero for a singular subset (C++: an empty Scatter). */
} Scatter;

typedef struct {
  size_t* rows; /* h sorted rows. */
  Scatter sc;
  int converged;
} Cand;

typedef struct {
  const long double* x; /* n x p scaled observations. */
  size_t n, p, h;
  /* Scratch. */
  long double *scatter, *difference, *L, *radius, *mean, *contrast, *upper, *whitened, *dist, *values;
  size_t* rowbuf;
  struct Keyed {
    long double key;
    size_t index;
  } * keyed;
} Ctx;

static int scatter_alloc(Scatter* s, size_t p) {
  memset(s, 0, sizeof *s);
  s->origin = lalloc(p);
  s->offset = lalloc(p);
  s->deviation = lalloc(p);
  s->lower = lalloc(p * p);
  return s->origin && s->offset && s->deviation && s->lower;
}

static void scatter_free(Scatter* s) {
  datamunge_free(s->origin);
  datamunge_free(s->offset);
  datamunge_free(s->deviation);
  datamunge_free(s->lower);
}

static int cand_alloc(Cand* c, size_t h, size_t p) {
  memset(c, 0, sizeof *c);
  c->rows = zalloc(h);
  return scatter_alloc(&c->sc, p) && c->rows;
}

static void cand_free(Cand* c) {
  datamunge_free(c->rows);
  scatter_free(&c->sc);
}

static void cand_swap(Cand* a, Cand* b) {
  const Cand t = *a;
  *a = *b;
  *b = t;
}

static int keyed_cmp(const void* pa, const void* pb) {
  const struct Keyed* a = (const struct Keyed*)pa;
  const struct Keyed* b = (const struct Keyed*)pb;
  if (a->key < b->key) return -1;
  if (b->key < a->key) return 1;
  return a->index < b->index ? -1 : (b->index < a->index ? 1 : 0);
}

static int size_cmp(const void* pa, const void* pb) {
  const size_t a = *(const size_t*)pa, b = *(const size_t*)pb;
  return a < b ? -1 : (b < a ? 1 : 0);
}

static int ld_cmp(const void* pa, const void* pb) {
  const long double a = *(const long double*)pa, b = *(const long double*)pb;
  return a < b ? -1 : (b < a ? 1 : 0);
}

/* Lower Cholesky factor of the correlation from orthonormal centred contrasts (into lower). */
static void factor_contrasts(Ctx* c, const size_t* rows_in, size_t m, const long double* deviation, long double* lower) {
  const size_t p = c->p;
  const long double* x = c->x;
  for (size_t a = 0; a < p * p; ++a) c->upper[a] = 0.0L;
  for (size_t k = 0; k < m; ++k) c->radius[rows_in[k]] = 0.0L;
  for (size_t k = 0; k < m; ++k) {
    const size_t row = rows_in[k];
    for (size_t j = 0; j < p; ++j) c->radius[row] = max_l(c->radius[row], fabsl(x[row * p + j]));
  }
  /* Stable sort by radius: key ties keep the input order. */
  for (size_t k = 0; k < m; ++k) {
    c->keyed[k].key = c->radius[rows_in[k]];
    c->keyed[k].index = k;
  }
  qsort(c->keyed, m, sizeof *c->keyed, keyed_cmp);
  for (size_t k = 0; k < m; ++k) c->rowbuf[k] = rows_in[c->keyed[k].index];
  const size_t* rows = c->rowbuf;
  for (size_t j = 0; j < p; ++j) c->mean[j] = x[rows[0] * p + j];
  for (size_t j = 0; j < p; ++j) c->contrast[j] = 0.0L;
  for (size_t i = 1; i < m; ++i) {
    const long double factor = sqrtl(((long double)i / (long double)(i + 1)) / (long double)m);
    for (size_t j = 0; j < p; ++j) {
      const long double difference = x[rows[i] * p + j] - c->mean[j];
      c->contrast[j] = (difference / deviation[j]) * factor;
      c->mean[j] += difference / (long double)(i + 1);
    }
    /* Insert an orthonormal centred contrast into the triangular factor. */
    for (size_t j = 0; j < p; ++j) {
      if (c->contrast[j] == 0) continue;
      const long double length = hypotl(c->upper[j * p + j], c->contrast[j]);
      const long double cosine = c->upper[j * p + j] / length, sine = c->contrast[j] / length;
      c->upper[j * p + j] = length;
      for (size_t k = j + 1; k < p; ++k) {
        const long double previous = c->upper[j * p + k];
        c->upper[j * p + k] = cosine * previous + sine * c->contrast[k];
        c->contrast[k] = cosine * c->contrast[k] - sine * previous;
      }
    }
  }
  for (size_t j = 0; j < p; ++j)
    for (size_t k = 0; k < p; ++k) lower[j * p + k] = c->upper[k * p + j];
}

static datamunge_status fit_subset(Ctx* c, const size_t* rows, size_t m, Scatter* r) {
  const size_t p = c->p;
  const long double* x = c->x;
  r->ok = 0;
  r->log_det = 0;
  for (size_t j = 0; j < p; ++j) {
    r->origin[j] = x[rows[0] * p + j];
    r->offset[j] = 0.0L;
    r->deviation[j] = 0.0L;
  }
  for (size_t k = 0; k < m; ++k)
    for (size_t j = 0; j < p; ++j) r->offset[j] += x[rows[k] * p + j] - r->origin[j];
  for (size_t j = 0; j < p; ++j) r->offset[j] /= (long double)m;
  long double* scatter = c->scatter;
  for (size_t a = 0; a < p * p; ++a) scatter[a] = 0.0L;
  for (size_t k = 0; k < m; ++k) {
    for (size_t j = 0; j < p; ++j) c->difference[j] = (x[rows[k] * p + j] - r->origin[j]) - r->offset[j];
    for (size_t j = 0; j < p; ++j)
      for (size_t l = 0; l <= j; ++l) scatter[j * p + l] += c->difference[j] * c->difference[l];
  }
  for (size_t j = 0; j < p; ++j) {
    if (!(scatter[j * p + j] > 0)) return DATAMUNGE_OK;
    r->deviation[j] = sqrtl(scatter[j * p + j] / (long double)m);
  }
  for (size_t j = 0; j < p; ++j) {
    for (size_t l = 0; l < j; ++l)
      scatter[j * p + l] = scatter[l * p + j] = ((scatter[j * p + l] / (long double)m) / r->deviation[j]) / r->deviation[l];
    scatter[j * p + j] = 1;
  }
  for (size_t a = 0; a < p * p; ++a) c->L[a] = 0.0L;
  int ok = 0;
  DATAMUNGE_TRY(datamunge_linalg_cholesky_ld(datamunge_cmat_ld_of(scatter, p, p), datamunge_mat_ld_of(c->L, p, p), &ok));
  const double cutoff = 8 * sqrt(DBL_EPSILON);
  int resolved = ok;
  for (size_t j = 0; j < p && resolved; ++j) resolved = c->L[j * p + j] > cutoff;
  if (resolved)
    memcpy(r->lower, c->L, p * p * sizeof *r->lower);
  else
    factor_contrasts(c, rows, m, r->deviation, r->lower);
  const long double precision = 64 * LDBL_EPSILON * (long double)(p < m ? m : p);
  for (size_t j = 0; j < p; ++j) {
    if (!(r->lower[j * p + j] > precision)) {
      r->log_det = 0;
      return DATAMUNGE_OK;
    }
    r->log_det += 2 * (logl(r->deviation[j]) + logl(r->lower[j * p + j]));
  }
  r->ok = 1;
  return DATAMUNGE_OK;
}

static void distances(const Ctx* c, const Scatter* s, long double* result) {
  const size_t n = c->n, p = c->p;
  for (size_t i = 0; i < n; ++i) {
    result[i] = 0.0L;
    for (size_t j = 0; j < p; ++j) {
      long double value = ((c->x[i * p + j] - s->origin[j]) - s->offset[j]) / s->deviation[j];
      for (size_t k = 0; k < j; ++k) value -= s->lower[j * p + k] * c->whitened[k];
      c->whitened[j] = value / s->lower[j * p + j];
      result[i] += c->whitened[j] * c->whitened[j];
    }
  }
}

/* The h rows smallest by (distance, index), sorted by index. */
static void nearest(Ctx* c, const long double* distance, size_t count, size_t h, size_t* rows) {
  for (size_t i = 0; i < count; ++i) {
    c->keyed[i].key = distance[i];
    c->keyed[i].index = i;
  }
  if (h < count) qsort(c->keyed, count, sizeof *c->keyed, keyed_cmp);
  for (size_t i = 0; i < h; ++i) rows[i] = c->keyed[i].index;
  qsort(rows, h, sizeof *rows, size_cmp);
}

static datamunge_status candidate(Ctx* c, const size_t* rows, Cand* out) {
  if (out->rows != rows) memcpy(out->rows, rows, c->h * sizeof *rows);
  DATAMUNGE_TRY(fit_subset(c, out->rows, c->h, &out->sc));
  if (!out->sc.ok) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, MCD "a selected support has singular scatter");
  out->converged = 0;
  return DATAMUNGE_OK;
}

static int rows_cmp(const size_t* a, const size_t* b, size_t h) {
  for (size_t i = 0; i < h; ++i)
    if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
  return 0;
}

static int better(const Cand* a, const Cand* b, size_t h) {
  if (a->sc.log_det != b->sc.log_det) return a->sc.log_det < b->sc.log_det;
  const int c = rows_cmp(a->rows, b->rows, h);
  if (c != 0) return c < 0;
  return a->converged && !b->converged;
}

static size_t gcd_z(size_t a, size_t b) {
  while (b != 0) {
    const size_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

static int enumerable(size_t n, size_t h, size_t limit) {
  if (limit == 0) return 0;
  size_t count = 1;
  const size_t k = h < n - h ? h : n - h;
  for (size_t i = 1; i <= k; ++i) {
    const size_t numerator = n - k + i;
    const size_t divisor = gcd_z(numerator, i);
    const size_t multiply = numerator / divisor;
    count /= i / divisor;
    if (count > limit / multiply) return 0;
    count *= multiply;
  }
  return 1;
}

static int advance(size_t* rows, size_t m, size_t n) {
  for (size_t i = m; i-- > 0;) {
    if (rows[i] < n - (m - i)) {
      ++rows[i];
      for (size_t j = i + 1; j < m; ++j) rows[j] = rows[j - 1] + 1;
      return 1;
    }
  }
  return 0;
}

/* Concentration steps on *current (next is scratch). */
static datamunge_status concentrate(Ctx* c, Cand* current, Cand* next, size_t steps) {
  const size_t h = c->h;
  for (size_t i = 0; i < steps && !current->converged; ++i) {
    distances(c, &current->sc, c->dist);
    nearest(c, c->dist, c->n, h, next->rows);
    if (rows_cmp(next->rows, current->rows, h) == 0) {
      current->converged = 1;
      break;
    }
    DATAMUNGE_TRY(candidate(c, next->rows, next));
    /* Stop on a stable determinant rather than cycling on tied supports. */
    if (!better(next, current, h)) {
      const long double tolerance = 64 * LDBL_EPSILON * max_l(1.0L, fabsl(current->sc.log_det));
      current->converged = next->sc.log_det - current->sc.log_det <= tolerance;
      break;
    }
    cand_swap(current, next);
  }
  return DATAMUNGE_OK;
}

static long double median(long double* values, size_t count) {
  qsort(values, count, sizeof *values, ld_cmp);
  const size_t middle = count / 2;
  return count % 2 ? values[middle] : midpoint_l(values[middle - 1], values[middle]);
}

static datamunge_status median_start(Ctx* c, size_t* rows) {
  const size_t n = c->n, p = c->p;
  long double* squared = c->dist;
  for (size_t i = 0; i < n; ++i) squared[i] = 0.0L;
  for (size_t j = 0; j < p; ++j) {
    for (size_t i = 0; i < n; ++i) c->values[i] = c->x[i * p + j];
    const long double center = median(c->values, n);
    for (size_t i = 0; i < n; ++i) c->values[i] = fabsl(c->values[i] - center);
    long double scale = median(c->values, n);
    if (scale == 0) {
      scale = c->values[0];
      for (size_t i = 1; i < n; ++i)
        if (scale < c->values[i]) scale = c->values[i];
    }
    if (scale == 0) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, MCD "a feature has no variation");
    for (size_t i = 0; i < n; ++i) {
      const long double deviation = (c->x[i * p + j] - center) / scale;
      squared[i] += deviation * deviation;
    }
  }
  nearest(c, squared, n, c->h, rows);
  return DATAMUNGE_OK;
}

/* Retained FAST-MCD candidates in `better` order. */
typedef struct {
  Cand fin[RETAINED + 1];
  size_t count;
  Cand trial, next;
} Finalists;

static datamunge_status screen(Ctx* c, Finalists* f, const size_t* rows) {
  const size_t h = c->h;
  DATAMUNGE_TRY(candidate(c, rows, &f->trial));
  DATAMUNGE_TRY(concentrate(c, &f->trial, &f->next, 2));
  for (size_t i = 0; i < f->count; ++i)
    if (rows_cmp(f->fin[i].rows, f->trial.rows, h) == 0) return DATAMUNGE_OK;
  size_t insertion = 0;
  while (insertion < f->count && better(&f->fin[insertion], &f->trial, h)) ++insertion;
  if (f->count < RETAINED || insertion != f->count) {
    const Cand spare = f->fin[f->count];
    for (size_t i = f->count; i > insertion; --i) f->fin[i] = f->fin[i - 1];
    f->fin[insertion] = f->trial;
    f->trial = spare;
    ++f->count;
    if (f->count > RETAINED) f->count = RETAINED; /* the last one stays allocated as the spare */
  }
  return DATAMUNGE_OK;
}

static datamunge_status approximate(Ctx* c, const datamunge_stats_MCDOptions* options, Finalists* f, size_t* best) {
  const size_t n = c->n, p = c->p, h = c->h;
  size_t* order = zalloc(n);
  size_t* seed = zalloc(h);
  Scatter initial;
  datamunge_status st = DATAMUNGE_OK;
  if (!order || !seed || !scatter_alloc(&initial, p)) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) order[i] = i;
  if ((st = fit_subset(c, order, n, &initial)) != DATAMUNGE_OK) goto done;
  if (initial.ok) {
    distances(c, &initial, c->dist);
    nearest(c, c->dist, n, h, seed);
    if ((st = screen(c, f, seed)) != DATAMUNGE_OK) goto done;
  }
  if ((st = median_start(c, seed)) != DATAMUNGE_OK || (st = screen(c, f, seed)) != DATAMUNGE_OK) goto done;
  {
    datamunge_random_MersenneTwister64 engine;
    datamunge_random_MersenneTwister64_seed(&engine, options->seed);
    datamunge_random_Source source = datamunge_random_MersenneTwister64_source(&engine);
    for (size_t start = 0; start < options->random_starts; ++start) {
      for (size_t i = 0; i < n; ++i) order[i] = i;
      size_t seeded = 0;
      initial.ok = 0;
      for (size_t j = 0; j < h; ++j) {
        uint64_t picked = 0;
        if ((st = datamunge_random_uniform_u64(&source, j, n - 1, &picked)) != DATAMUNGE_OK) goto done;
        const size_t t = order[j];
        order[j] = order[picked];
        order[picked] = t;
        seed[seeded++] = order[j];
        if (seeded > p) {
          if ((st = fit_subset(c, seed, seeded, &initial)) != DATAMUNGE_OK) goto done;
          if (initial.ok) break;
        }
      }
      if (!initial.ok) {
        st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, MCD "an elemental start reached a singular support");
        goto done;
      }
      distances(c, &initial, c->dist);
      nearest(c, c->dist, n, h, seed);
      if ((st = screen(c, f, seed)) != DATAMUNGE_OK) goto done;
    }
  }
  if ((st = concentrate(c, &f->fin[0], &f->next, options->max_c_steps)) != DATAMUNGE_OK) goto done;
  *best = 0;
  for (size_t i = 1; i < f->count; ++i) {
    if ((st = concentrate(c, &f->fin[i], &f->next, options->max_c_steps)) != DATAMUNGE_OK) goto done;
    if (better(&f->fin[i], &f->fin[*best], h)) *best = i;
  }
done:
  datamunge_free(order);
  datamunge_free(seed);
  scatter_free(&initial);
  return st;
}

static datamunge_status output(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, MCD "fitted value exceeds finite reporting range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

static datamunge_status restore(const Scatter* s, const long double* scales, size_t p, double correction,
                                double* location, double* covariance) {
  for (size_t j = 0; j < p; ++j) {
    DATAMUNGE_TRY(output((s->origin[j] + s->offset[j]) * scales[j], &location[j]));
    for (size_t k = 0; k <= j; ++k) {
      long double correlation = 0;
      for (size_t a = 0; a <= k; ++a) correlation += s->lower[j * p + a] * s->lower[k * p + a];
      const long double value = ((correlation * correction) * (s->deviation[j] * scales[j])) * (s->deviation[k] * scales[k]);
      double v = 0;
      DATAMUNGE_TRY(output(value, &v));
      covariance[j * p + k] = covariance[k * p + j] = v;
    }
    if (covariance[j * p + j] == 0)
      return datamunge_error(DATAMUNGE_OVERFLOW, MCD "covariance variance underflows double precision");
  }
  return DATAMUNGE_OK;
}

static void report_distances(const long double* distance, size_t n, double correction, double* out) {
  for (size_t i = 0; i < n; ++i) {
    const long double scaled = distance[i] / correction;
    out[i] = scaled > DBL_MAX ? INFINITY : (double)scaled;
  }
}

void datamunge_stats_MCDResult_clear(datamunge_stats_MCDResult* r) {
  if (!r) return;
  datamunge_free(r->raw_location);
  datamunge_free(r->raw_covariance);
  datamunge_free(r->support);
  datamunge_free(r->raw_squared_distances);
  datamunge_free(r->location);
  datamunge_free(r->covariance);
  datamunge_free(r->reweighted_rows);
  datamunge_free(r->squared_distances);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_stats_minimum_covariance_determinant(datamunge_cmat_f64 observations,
                                                                const datamunge_stats_MCDOptions* options,
                                                                datamunge_stats_MCDResult* out) {
  memset(out, 0, sizeof *out);
  const size_t n = observations.rows, p = observations.cols;
  int bad = p == 0 || n <= p || !(options->reweight_probability > 0 && options->reweight_probability < 1) ||
            options->max_c_steps == 0;
  for (size_t i = 0; !bad && i < n; ++i)
    for (size_t j = 0; j < p; ++j)
      if (!isfinite(AT(observations, i, j))) bad = 1;
  if (bad) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, MCD "invalid data or search controls");
  const size_t h = options->support_size ? options->support_size : p + (n - p + 1) / 2;
  if (h <= p || h > n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, MCD "support must exceed dimension and fit the sample");
  if (n > ((size_t)PTRDIFF_MAX / sizeof(long double)) / p)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, MCD "dense workspace exceeds storage capacity");

  Ctx c;
  memset(&c, 0, sizeof c);
  c.n = n;
  c.p = p;
  c.h = h;
  Finalists f;
  memset(&f, 0, sizeof f);
  long double* x = lalloc(n * p);
  long double* scales = lalloc(p);
  long double* raw_distances = lalloc(n);
  Scatter reweighted;
  memset(&reweighted, 0, sizeof reweighted);
  datamunge_status st = DATAMUNGE_OK;
  c.scatter = lalloc(p * p);
  c.difference = lalloc(p);
  c.L = lalloc(p * p);
  c.radius = lalloc(n);
  c.mean = lalloc(p);
  c.contrast = lalloc(p);
  c.upper = lalloc(p * p);
  c.whitened = lalloc(p);
  c.dist = lalloc(n);
  c.values = lalloc(n);
  c.rowbuf = zalloc(n);
  c.keyed = (struct Keyed*)datamunge_calloc(n, sizeof *c.keyed);
  if (!x || !scales || !raw_distances || !c.scatter || !c.difference || !c.L || !c.radius || !c.mean || !c.contrast ||
      !c.upper || !c.whitened || !c.dist || !c.values || !c.rowbuf || !c.keyed || !scatter_alloc(&reweighted, p)) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < RETAINED + 1; ++i) {
    if (!cand_alloc(&f.fin[i], h, p)) {
      st = no_memory();
      goto done;
    }
  }
  if (!cand_alloc(&f.trial, h, p) || !cand_alloc(&f.next, h, p)) {
    st = no_memory();
    goto done;
  }
  for (size_t j = 0; j < p; ++j) {
    for (size_t i = 0; i < n; ++i) scales[j] = max_l(scales[j], fabsl((long double)AT(observations, i, j)));
    if (scales[j] == 0) {
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, MCD "a feature has no variation");
      goto done;
    }
    for (size_t i = 0; i < n; ++i) x[i * p + j] = AT(observations, i, j) / scales[j];
  }
  c.x = x;
  const int exact = h == n || enumerable(n, h, options->exact_subset_limit);
  Cand* raw = NULL;
  if (exact) {
    Cand* best = &f.fin[0];
    Cand* next = &f.fin[1];
    size_t* rows = f.trial.rows;
    for (size_t i = 0; i < h; ++i) rows[i] = i;
    if ((st = candidate(&c, rows, best)) != DATAMUNGE_OK) goto done;
    while (advance(rows, h, n)) {
      if ((st = candidate(&c, rows, next)) != DATAMUNGE_OK) goto done;
      if (better(next, best, h)) cand_swap(next, best);
    }
    best->converged = 1;
    raw = best;
  } else {
    size_t best = 0;
    if ((st = approximate(&c, options, &f, &best)) != DATAMUNGE_OK) goto done;
    raw = &f.fin[best];
  }

  out->p = p;
  out->n = n;
  out->exact_search = exact;
  out->converged = raw->converged;
  out->support_count = h;
  out->raw_location = (double*)datamunge_calloc(p, sizeof(double));
  out->raw_covariance = (double*)datamunge_calloc(p * p, sizeof(double));
  out->support = zalloc(h);
  out->raw_squared_distances = (double*)datamunge_calloc(n, sizeof(double));
  out->location = (double*)datamunge_calloc(p, sizeof(double));
  out->covariance = (double*)datamunge_calloc(p * p, sizeof(double));
  out->reweighted_rows = zalloc(n);
  out->squared_distances = (double*)datamunge_calloc(n, sizeof(double));
  if (!out->raw_location || !out->raw_covariance || !out->support || !out->raw_squared_distances || !out->location ||
      !out->covariance || !out->reweighted_rows || !out->squared_distances) {
    st = no_memory();
    goto done;
  }
  memcpy(out->support, raw->rows, h * sizeof *raw->rows);
  {
    const double dimension = (double)p;
    const double fraction = (double)h / (double)n;
    double raw_correction = 1;
    if (h != n) {
      double q = 0, cdf = 0;
      if ((st = datamunge_random_chi_squared_quantile(fraction, dimension, &q)) != DATAMUNGE_OK ||
          (st = datamunge_random_chi_squared_cdf(q, dimension + 2, &cdf)) != DATAMUNGE_OK)
        goto done;
      raw_correction = fraction / cdf;
    }
    double cutoff = 0, cdf = 0;
    if ((st = datamunge_random_chi_squared_quantile(options->reweight_probability, dimension, &cutoff)) != DATAMUNGE_OK ||
        (st = datamunge_random_chi_squared_cdf(cutoff, dimension + 2, &cdf)) != DATAMUNGE_OK)
      goto done;
    const double correction = options->reweight_probability / cdf;
    out->raw_consistency_factor = raw_correction;
    out->reweight_consistency_factor = correction;
    out->reweight_cutoff = cutoff;
    if ((st = restore(&raw->sc, scales, p, raw_correction, out->raw_location, out->raw_covariance)) != DATAMUNGE_OK)
      goto done;
    distances(&c, &raw->sc, raw_distances);
    report_distances(raw_distances, n, raw_correction, out->raw_squared_distances);
    for (size_t i = 0; i < n; ++i)
      if (raw_distances[i] / raw_correction <= cutoff) out->reweighted_rows[out->reweighted_count++] = i;
    if (out->reweighted_count <= p) {
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, MCD "too few reweighted rows for full scatter");
      goto done;
    }
    if ((st = fit_subset(&c, out->reweighted_rows, out->reweighted_count, &reweighted)) != DATAMUNGE_OK) goto done;
    if (!reweighted.ok) {
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, MCD "reweighted scatter is singular");
      goto done;
    }
    if ((st = restore(&reweighted, scales, p, correction, out->location, out->covariance)) != DATAMUNGE_OK) goto done;
    distances(&c, &reweighted, raw_distances);
    report_distances(raw_distances, n, correction, out->squared_distances);
  }
done:
  for (size_t i = 0; i < RETAINED + 1; ++i) cand_free(&f.fin[i]);
  cand_free(&f.trial);
  cand_free(&f.next);
  scatter_free(&reweighted);
  datamunge_free(x);
  datamunge_free(scales);
  datamunge_free(raw_distances);
  datamunge_free(c.scatter);
  datamunge_free(c.difference);
  datamunge_free(c.L);
  datamunge_free(c.radius);
  datamunge_free(c.mean);
  datamunge_free(c.contrast);
  datamunge_free(c.upper);
  datamunge_free(c.whitened);
  datamunge_free(c.dist);
  datamunge_free(c.values);
  datamunge_free(c.rowbuf);
  datamunge_free(c.keyed);
  if (st != DATAMUNGE_OK) datamunge_stats_MCDResult_clear(out);
  return st;
}
