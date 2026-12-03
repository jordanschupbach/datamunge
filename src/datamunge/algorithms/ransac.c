/** @file ransac.c
 *  @brief Sampled-line RANSAC with widened geometry and TLS refit (see ransac.h). */
#include <datamunge/algorithms/ransac.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

typedef datamunge_algorithms_RansacLine rs_line;

static datamunge_status rs_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "RANSAC: out of memory"); }

/** @brief Narrows to a finite double. */
static datamunge_status rs_narrow(long double value, double* out) {
  const double x = (double)value;
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_OVERFLOW, "RANSAC: geometric range");
  *out = x;
  return DATAMUNGE_OK;
}

static datamunge_status rs_distance(const rs_line* line, double x, double y, double* out) {
  return rs_narrow(fabsl((long double)line->a * x + (long double)line->b * y + line->c), out);
}

static datamunge_status rs_grow(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t grow = *cap ? *cap : 16;
  while (grow < need) {
    if (grow > SIZE_MAX / 2) return rs_oom();
    grow *= 2;
  }
  if (grow > SIZE_MAX / elem) return rs_oom();
  void* q = datamunge_realloc(*p, grow * elem);
  if (!q) return rs_oom();
  *p = q;
  *cap = grow;
  return DATAMUNGE_OK;
}

static datamunge_status rs_mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

typedef struct rs_state {
  const double *x, *y;
  size_t n;
  double threshold;
  const datamunge_algorithms_RansacOptions* o;
  datamunge_algorithms_RansacRun* out;
} rs_state;

static datamunge_status rs_tick(rs_state* s) {
  datamunge_algorithms_RansacRun* out = s->out;
  if (out->distance_tests == SIZE_MAX || (s->o->max_distance_tests && out->distance_tests >= s->o->max_distance_tests))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RANSAC: distance policy");
  ++out->distance_tests;
  return DATAMUNGE_OK;
}

/** @brief Scores @p line on every point into @p mask (n flags). */
static datamunge_status rs_score(rs_state* s, rs_line* line, char* mask) {
  for (size_t k = 0; k < s->n; ++k) {
    DATAMUNGE_TRY(rs_tick(s));
    double d = 0;
    DATAMUNGE_TRY(rs_distance(line, s->x[k], s->y[k], &d));
    if (d <= s->threshold) {
      mask[k] = 1;
      ++line->inlier_count;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Orthogonal (TLS) line through the flagged points of @p mask (count of them). */
static datamunge_status rs_tls(const double* x, const double* y, size_t n, const char* mask, size_t count,
                               rs_line* line) {
  long double mx = 0, my = 0;
  for (size_t i = 0; i < n; ++i)
    if (mask[i]) {
      mx += x[i];
      my += y[i];
    }
  mx /= count;
  my /= count;
  long double xx = 0, yy = 0, xy = 0;
  for (size_t i = 0; i < n; ++i)
    if (mask[i]) {
      const long double dx = (long double)x[i] - mx, dy = (long double)y[i] - my;
      xx += dx * dx;
      yy += dy * dy;
      xy += dx * dy;
    }
  const long double theta = .5L * atan2l(2 * xy, xx - yy), a = -sinl(theta), b = cosl(theta);
  DATAMUNGE_TRY(rs_narrow(a, &line->a));
  DATAMUNGE_TRY(rs_narrow(b, &line->b));
  return rs_narrow(-(a * mx + b * my), &line->c);
}

static datamunge_status rs_solve(rs_state* s, size_t iterations, uint64_t seed, bool capture, char* scratch) {
  const size_t n = s->n;
  const double *x = s->x, *y = s->y;
  const datamunge_algorithms_RansacOptions* o = s->o;
  datamunge_algorithms_RansacRun* out = s->out;
  datamunge_random_MersenneTwister64 mt;
  datamunge_random_MersenneTwister64_seed(&mt, seed);
  datamunge_random_Source src = datamunge_random_source(rs_mt_next, &mt);
  size_t history = 0, trial_cap = 0, mask_cap = 0, mask_pool = 0;
  for (size_t trial = 0; trial < iterations; ++trial) {
    uint64_t i = 0, j = 0;
    DATAMUNGE_TRY(datamunge_random_uniform_u64(&src, 0, n - 1, &i));
    DATAMUNGE_TRY(datamunge_random_uniform_u64(&src, 0, n - 1, &j));
    out->draws += 2;
    datamunge_algorithms_RansacTrial rec;
    memset(&rec, 0, sizeof rec);
    rec.iteration = trial;
    rec.first = (size_t)i;
    rec.second = (size_t)j;
    if (i == j) {
      rec.kind = DATAMUNGE_ALGORITHMS_RANSAC_DUPLICATE_INDEX;
      ++out->skipped_duplicates;
    } else if (x[i] == x[j] && y[i] == y[j]) {
      rec.kind = DATAMUNGE_ALGORITHMS_RANSAC_COINCIDENT_POINTS;
      ++out->skipped_coincident;
    } else {
      rec.kind = DATAMUNGE_ALGORITHMS_RANSAC_SCORED;
      const long double dx = (long double)x[j] - x[i], dy = (long double)y[j] - y[i], norm = hypotl(dx, dy),
                        a = dy / norm, b = -dx / norm;
      rs_line line;
      memset(&line, 0, sizeof line);
      DATAMUNGE_TRY(rs_narrow(a, &line.a));
      DATAMUNGE_TRY(rs_narrow(b, &line.b));
      DATAMUNGE_TRY(rs_narrow(-(a * x[i] + b * y[i]), &line.c));
      memset(scratch, 0, n);
      DATAMUNGE_TRY(rs_score(s, &line, scratch));
      rec.a = line.a;
      rec.b = line.b;
      rec.c = line.c;
      rec.count = line.inlier_count;
      rec.improved = line.inlier_count > out->hypothesis.inlier_count;
      if (rec.improved) {
        out->hypothesis.a = line.a;
        out->hypothesis.b = line.b;
        out->hypothesis.c = line.c;
        out->hypothesis.inlier_count = line.inlier_count;
        memcpy(out->hypothesis.inliers, scratch, n);
        out->hypothesis.mask_size = n;
        out->found = true;
        out->winning_trial = trial;
      }
      if (capture) rec.mask_size = n;
    }
    if (capture) {
      const size_t cost = rec.mask_size + 1;
      if (cost > SIZE_MAX - history ||
          (o->max_trace_entries && (history > o->max_trace_entries || cost > o->max_trace_entries - history)))
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RANSAC: history policy");
      history += cost;
      if (rec.mask_size) {
        DATAMUNGE_TRY(rs_grow((void**)&out->trial_masks, &mask_cap, mask_pool + n, 1));
        memcpy(out->trial_masks + mask_pool, scratch, n);
        rec.mask_offset = mask_pool;
        mask_pool += n;
      }
      DATAMUNGE_TRY(rs_grow((void**)&out->trials, &trial_cap, out->trial_count + 1, sizeof *out->trials));
      out->trials[out->trial_count++] = rec;
    }
  }
  out->hypothesis.trials = iterations;
  out->line.trials = iterations;
  if (!out->found) return DATAMUNGE_OK;
  /* line = hypothesis (deep copy of the mask) */
  out->line.a = out->hypothesis.a;
  out->line.b = out->hypothesis.b;
  out->line.c = out->hypothesis.c;
  out->line.inlier_count = out->hypothesis.inlier_count;
  out->line.mask_size = n;
  memcpy(out->line.inliers, out->hypothesis.inliers, n);
  if (out->hypothesis.inlier_count >= 2) {
    DATAMUNGE_TRY(rs_tls(x, y, n, out->hypothesis.inliers, out->hypothesis.inlier_count, &out->line));
    out->refitted = true;
    out->line.inlier_count = 0;
    memset(out->line.inliers, 0, n);
    DATAMUNGE_TRY(rs_score(s, &out->line, out->line.inliers));
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_RansacRun_free(datamunge_algorithms_RansacRun* run) {
  if (!run) return;
  datamunge_free(run->hypothesis.inliers);
  datamunge_free(run->line.inliers);
  datamunge_free(run->trials);
  datamunge_free(run->trial_masks);
  memset(run, 0, sizeof *run);
  run->winning_trial = SIZE_MAX;
}

datamunge_status datamunge_algorithms_ransac_line(const double* x, const double* y, size_t n, double threshold,
                                                  size_t iterations, uint64_t seed,
                                                  const datamunge_algorithms_RansacOptions* o, bool capture,
                                                  datamunge_algorithms_RansacRun* out) {
  memset(out, 0, sizeof *out);
  out->winning_trial = SIZE_MAX;
  if (!isfinite(threshold) || threshold < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RANSAC: shape/threshold");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(x[i]) || !isfinite(y[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RANSAC: nonfinite coordinate");
  if ((o->max_points && n > o->max_points) || (o->max_trials && iterations > o->max_trials) || iterations > SIZE_MAX / 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RANSAC: input/trial capacity");
  if (n < 2) return DATAMUNGE_OK;
  char* scratch = (char*)datamunge_calloc(n, 1);
  out->hypothesis.inliers = (char*)datamunge_calloc(n, 1);
  out->line.inliers = (char*)datamunge_calloc(n, 1);
  datamunge_status st = DATAMUNGE_OK;
  if (!scratch || !out->hypothesis.inliers || !out->line.inliers) st = rs_oom();
  if (st == DATAMUNGE_OK) {
    rs_state s = {x, y, n, threshold, o, out};
    st = rs_solve(&s, iterations, seed, capture, scratch);
  }
  datamunge_free(scratch);
  if (st == DATAMUNGE_OK && !out->found) {
    /* No hypothesis: both lines keep empty masks. */
    datamunge_free(out->hypothesis.inliers);
    datamunge_free(out->line.inliers);
    out->hypothesis.inliers = out->line.inliers = NULL;
  }
  if (st != DATAMUNGE_OK) datamunge_algorithms_RansacRun_free(out);
  return st;
}

/** @brief Ceiling of the logarithmic success bound. */
static datamunge_status rs_attempts(long double good, double target, size_t* out) {
  if (!isfinite(target) || target < 0 || target > 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RANSAC probability: target");
  if (target == 0) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  if (good >= 1) {
    *out = 1;
    return DATAMUNGE_OK;
  }
  if (good <= 0 || target == 1) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "RANSAC probability: no finite bound");
  const long double n = ceill(log1pl(-(long double)target) / log1pl(-good));
  if (!isfinite(n) || n > (long double)SIZE_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RANSAC probability: count range");
  *out = (size_t)n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_ransac_required_iterations(double w, size_t sample, double p, size_t* out) {
  if (!isfinite(w) || w < 0 || w > 1 || !sample)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RANSAC probability: fraction/sample");
  return rs_attempts(powl((long double)w, (long double)sample), p, out);
}

datamunge_status datamunge_algorithms_ransac_pair_iterations(size_t inliers, size_t total, double p, size_t* out) {
  if (!total || inliers > total) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RANSAC probability: counts");
  const long double good =
      inliers < 2 ? 0 : ((long double)inliers / total) * ((long double)(inliers - 1) / total);
  return rs_attempts(good, p, out);
}

datamunge_status datamunge_algorithms_ransac_example_points(size_t inliers, size_t outliers, uint64_t seed,
                                                            size_t max_points, double** x, double** y,
                                                            char** generated_inlier) {
  *x = *y = NULL;
  *generated_inlier = NULL;
  if (outliers > SIZE_MAX - inliers || (max_points && inliers + outliers > max_points))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RANSAC fixture: allocation policy");
  const size_t n = inliers + outliers;
  if (n == 0) return DATAMUNGE_OK;
  if (n > SIZE_MAX / sizeof(double)) return rs_oom();
  double* px = (double*)datamunge_alloc(n * sizeof(double));
  double* py = (double*)datamunge_alloc(n * sizeof(double));
  char* pl = (char*)datamunge_alloc(n);
  datamunge_status st = (px && py && pl) ? DATAMUNGE_OK : rs_oom();
  datamunge_random_MersenneTwister64 mt;
  datamunge_random_MersenneTwister64_seed(&mt, seed);
  datamunge_random_Source src = datamunge_random_source(rs_mt_next, &mt);
  for (size_t i = 0; i < inliers && st == DATAMUNGE_OK; ++i) {
    double xv = 0, noise = 0;
    if ((st = datamunge_random_uniform(&src, 0, 10, &xv)) != DATAMUNGE_OK) break;
    if ((st = datamunge_random_normal_scaled(&src, 0, .05, &noise)) != DATAMUNGE_OK) break;
    px[i] = xv;
    py[i] = 2 * xv + 1 + noise;
    pl[i] = 1;
  }
  for (size_t i = inliers; i < n && st == DATAMUNGE_OK; ++i) {
    if ((st = datamunge_random_uniform(&src, 0, 10, &px[i])) != DATAMUNGE_OK) break;
    if ((st = datamunge_random_uniform(&src, -20, 40, &py[i])) != DATAMUNGE_OK) break;
    pl[i] = 0;
  }
  if (st != DATAMUNGE_OK) {
    datamunge_free(px);
    datamunge_free(py);
    datamunge_free(pl);
    return st;
  }
  *x = px;
  *y = py;
  *generated_inlier = pl;
  return DATAMUNGE_OK;
}
