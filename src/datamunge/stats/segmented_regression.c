/** @file segmented_regression.c
 *  @brief Exact coordinate searches of the continuous hinge least-squares criterion. */
#include <datamunge/stats/segmented_regression.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>

#include <float.h>
#include <math.h>
#include <string.h>

#define VAT(v, i) ((v).data[(ptrdiff_t)(i) * (v).stride])
typedef long double ld;

/* Data sorted by scaled predictor. */
typedef struct {
  ld *x, *y, *distinct;
  size_t n, nd;
  size_t* order;
  ld origin, span, response_scale;
} Data;

/* Shared scratch for design, factor and conditional fits (columns at most k + 2). */
typedef struct {
  ld *matrix, *U, *s, *V, *beta, *residuals, *q, *qa;
  size_t cols;
} Work;

/* Best segmentation of a search. */
typedef struct {
  ld *knots, *beta, *residuals;
  ld ss;
  int converged;
} Search;

static datamunge_status output(ld x, double* out) {
  if (!isfinite(x) || fabsl(x) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "segmented_regression: result exceeds finite double range");
  *out = (double)x;
  return DATAMUNGE_OK;
}

/* libstdc++ std::lerp. */
static ld lerpl_(ld a, ld b, ld t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const ld x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

static ld clampl_(ld v, ld lo, ld hi) {
  const ld t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

static size_t lower_bound(const ld* a, size_t n, ld v) {
  size_t lo = 0, len = n;
  while (len > 0) {
    const size_t half = len / 2;
    if (a[lo + half] < v) {
      lo += half + 1;
      len -= half + 1;
    } else {
      len = half;
    }
  }
  return lo;
}

static size_t upper_bound(const ld* a, size_t n, ld v) {
  size_t lo = 0, len = n;
  while (len > 0) {
    const size_t half = len / 2;
    if (!(v < a[lo + half])) {
      lo += half + 1;
      len -= half + 1;
    } else {
      len = half;
    }
  }
  return lo;
}

/* Conditional hinge design into w->matrix, omitting knot `omit` (k for none). */
static void design(const Data* d, const ld* knots, size_t k, size_t omit, Work* w) {
  const size_t cols = 2 + k - (omit < k);
  w->cols = cols;
  for (size_t i = 0; i < d->n; ++i) {
    ld* row = w->matrix + i * cols;
    for (size_t c = 0; c < cols; ++c) row[c] = 1;
    row[1] = d->x[i];
    size_t col = 2;
    for (size_t j = 0; j < k; ++j)
      if (j != omit) {
        const ld v = d->x[i] - knots[j];
        row[col++] = 0.0L < v ? v : 0.0L;
      }
  }
}

static datamunge_status decompose(const Data* d, Work* w) {
  const size_t n = d->n, p = w->cols;
  datamunge_linalg_SVDInfo info = {0, 0, 0};
  DATAMUNGE_TRY(datamunge_linalg_svd_ld(datamunge_cmat_ld_of(w->matrix, n, p), 0.0L, 60,
                                        datamunge_mat_ld_of(w->U, n, p), w->s, datamunge_mat_ld_of(w->V, p, p),
                                        &info));
  if (!info.converged || datamunge_linalg_SVDDecomposition_rank_ld(w->s, p, n, p, -1.0L) != p)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                           "segmented_regression: conditional hinge design lost numerical rank");
  return DATAMUNGE_OK;
}

static datamunge_status fit_linear(const Data* d, Work* w, ld* ss) {
  const size_t n = d->n, p = w->cols;
  DATAMUNGE_TRY(datamunge_linalg_SVDDecomposition_solve_ld(
      datamunge_cmat_ld_of(w->U, n, p), w->s, datamunge_cmat_ld_of(w->V, p, p), -1.0L,
      datamunge_cvec_ld_of(d->y, n), datamunge_vec_ld_of(w->beta, p)));
  ld total = 0;
  for (size_t i = 0; i < n; ++i) {
    ld r = d->y[i];
    for (size_t j = 0; j < p; ++j) r = fmal(-w->matrix[i * p + j], w->beta[j], r);
    w->residuals[i] = r;
    total += r * r;
  }
  *ss = total;
  return DATAMUNGE_OK;
}

static void coordinate_bounds(const Data* d, const ld* knots, size_t k, size_t index, size_t minimum, ld* lo,
                              ld* hi) {
  const size_t first = index == 0 ? 0 : lower_bound(d->distinct, d->nd, knots[index - 1]);
  const size_t last = index + 1 == k ? d->nd : upper_bound(d->distinct, d->nd, knots[index + 1]);
  if ((ptrdiff_t)(last - first) < (ptrdiff_t)minimum) {
    *lo = 1;
    *hi = 0;
    return;
  }
  *lo = d->distinct[first + (minimum - 1)];
  *hi = d->distinct[last - minimum];
}

typedef struct {
  ld lo, hi, aa, ab, bb, raw_aa, raw_ab, count, r, alpha, left, lower, upper;
  ld best, best_gain;
} Gap;

static void consider(Gap* g, ld t) {
  if (!(t >= g->lo && t <= g->hi)) return;
  const ld denominator = g->aa - 2 * t * g->ab + t * t * g->bb;
  const ld raw_norm = g->raw_aa - 2 * t * g->raw_ab + t * t * g->count;
  if (!(denominator > LDBL_EPSILON * (0.0L < raw_norm ? raw_norm : 0.0L))) return;
  const ld numerator = fmal(-t, g->r, g->alpha);
  const ld score = numerator * numerator / denominator;
  if (score > g->best_gain) {
    g->best_gain = score;
    g->best = clampl_(g->left + t, g->lower, g->upper);
  }
}

static datamunge_status best_coordinate(const Data* d, const ld* knots, size_t k, size_t index, size_t minimum,
                                        Work* w, ld* out) {
  ld lower, upper;
  coordinate_bounds(d, knots, k, index, minimum, &lower, &upper);
  if (lower == upper) {
    *out = lower;
    return DATAMUNGE_OK;
  }
  design(d, knots, k, index, w);
  DATAMUNGE_TRY(decompose(d, w));
  ld ss = 0;
  DATAMUNGE_TRY(fit_linear(d, w, &ss));
  const size_t p = w->cols, n = d->n;
  for (size_t j = 0; j < p; ++j) w->q[j] = w->qa[j] = 0;
  Gap g;
  g.raw_aa = g.raw_ab = g.r = g.alpha = 0;
  g.lower = lower;
  g.upper = upper;
  ld anchor = d->distinct[d->nd - 1];
  size_t i = n;
  g.best = knots[index];
  g.best_gain = -1;
  for (size_t gap = d->nd - 1; gap > 0; --gap) {
    const ld left = d->distinct[gap - 1];
    const ld right = d->distinct[gap];
    if (right < lower) break;
    const ld shift = anchor - left;
    const ld previous_count = (ld)(n - i);
    g.raw_aa += shift * (2 * g.raw_ab + shift * previous_count);
    g.raw_ab += shift * previous_count;
    g.alpha += shift * g.r;
    for (size_t j = 0; j < p; ++j) w->qa[j] += shift * w->q[j];
    anchor = left;
    while (i > 0 && d->x[i - 1] > left) {
      --i;
      const ld value = d->x[i] - left;
      g.raw_ab += value;
      g.raw_aa += value * value;
      g.r += w->residuals[i];
      g.alpha += w->residuals[i] * value;
      for (size_t j = 0; j < p; ++j) {
        w->q[j] += w->U[i * p + j];
        w->qa[j] += w->U[i * p + j] * value;
      }
    }
    if (left > upper) continue;
    g.count = (ld)(n - i);
    g.aa = g.raw_aa;
    g.ab = g.raw_ab;
    g.bb = g.count;
    for (size_t j = 0; j < p; ++j) {
      g.aa -= w->qa[j] * w->qa[j];
      g.ab -= w->qa[j] * w->q[j];
      g.bb -= w->q[j] * w->q[j];
    }
    g.left = left;
    g.lo = (left < lower ? lower : left) - left;
    g.hi = (upper < right ? upper : right) - left;
    consider(&g, knots[index] - left);
    consider(&g, g.lo);
    consider(&g, g.hi);
    const ld denominator = g.alpha * g.bb - g.r * g.ab;
    if (denominator != 0) consider(&g, (g.alpha * g.ab - g.r * g.aa) / denominator);
  }
  *out = g.best;
  return DATAMUNGE_OK;
}

static int feasible(const Data* d, const ld* knots, size_t k, size_t minimum) {
  for (size_t i = 0; i < k; ++i) {
    ld lo, hi;
    coordinate_bounds(d, knots, k, i, minimum, &lo, &hi);
    if (!(knots[i] >= lo && knots[i] <= hi)) return 0;
  }
  return 1;
}

static void place_knots(ld* knots, const ld* distinct, size_t offset, size_t parts, size_t first, size_t last,
                        size_t spacing, ld power) {
  const size_t extra = last - first - parts * spacing;
  for (size_t j = 1; j < parts; ++j) {
    const ld fraction = (ld)j / parts;
    const size_t shift = (size_t)roundl(extra * powl(fraction, power));
    knots[offset + j - 1] = distinct[first + j * spacing + shift];
  }
}

typedef struct {
  const Data* d;
  const datamunge_stats_SegmentedRegressionOptions* o;
  Work* w;
  int has_fixed;
  size_t fixed_index;
  ld fixed_location;
  Search* best;
  ld* trial; /* k knots */
} SearchContext;

static datamunge_status solve(SearchContext* c) {
  const size_t count = c->o->breakpoints, n = c->d->n;
  ld* knots = c->trial;
  int converged = 0;
  for (size_t sweep = 0; sweep < c->o->max_sweeps; ++sweep) {
    ld motion = 0;
    for (size_t j = 0; j < count; ++j) {
      if (c->has_fixed && j == c->fixed_index) continue;
      ld next = 0;
      DATAMUNGE_TRY(best_coordinate(c->d, knots, count, j, c->o->minimum_segment_size, c->w, &next));
      const ld m = fabsl(next - knots[j]);
      motion = motion < m ? m : motion;
      knots[j] = next;
    }
    if (count - (size_t)(c->has_fixed != 0) <= 1 || motion <= c->o->tolerance) {
      converged = 1;
      break;
    }
  }
  design(c->d, knots, count, count, c->w);
  DATAMUNGE_TRY(decompose(c->d, c->w));
  ld ss = 0;
  DATAMUNGE_TRY(fit_linear(c->d, c->w, &ss));
  Search* b = c->best;
  if (ss < b->ss || (ss == b->ss && converged)) {
    memcpy(b->knots, knots, count * sizeof(ld));
    memcpy(b->beta, c->w->beta, (count + 2) * sizeof(ld));
    memcpy(b->residuals, c->w->residuals, n * sizeof(ld));
    b->ss = ss;
    b->converged = converged;
  }
  return DATAMUNGE_OK;
}

/* Runs the spaced starts (and an optional warm start) into best (preallocated, ss reset here). */
static datamunge_status search(const Data* d, const datamunge_stats_SegmentedRegressionOptions* o, Work* w,
                               int has_fixed, size_t fixed_index, ld fixed_location, const ld* warm, Search* best,
                               ld* trial) {
  const size_t count = o->breakpoints, spacing = o->minimum_segment_size - 1, last = d->nd - 1;
  best->ss = INFINITY;
  best->converged = 0;
  SearchContext c = {d, o, w, has_fixed, fixed_index, fixed_location, best, trial};
  const size_t free_count = count - (size_t)(has_fixed != 0);
  if (has_fixed && free_count > 1 && warm) {
    memcpy(trial, warm, count * sizeof(ld));
    trial[fixed_index] = fixed_location;
    if (feasible(d, trial, count, o->minimum_segment_size)) DATAMUNGE_TRY(solve(&c));
  }
  const size_t starts = free_count <= 1 ? 1 : o->starts;
  for (size_t i = 0; i < starts; ++i) {
    ld power = 1.0L;
    if (i != 0) {
      const ld span = starts - 2.0L;
      power = expl(lerpl_(-1.0L, 1.0L, (i - 1.0L) / (1.0L < span ? span : 1.0L)));
    }
    for (size_t j = 0; j < count; ++j) trial[j] = 0;
    if (has_fixed) {
      const size_t left = upper_bound(d->distinct, d->nd, fixed_location);
      const size_t right = lower_bound(d->distinct, d->nd, fixed_location);
      place_knots(trial, d->distinct, 0, fixed_index + 1, 0, left - 1, spacing, power);
      place_knots(trial, d->distinct, fixed_index + 1, count - fixed_index, right, last, spacing, power);
      trial[fixed_index] = fixed_location;
    } else {
      place_knots(trial, d->distinct, 0, count + 1, 0, last, spacing, power);
    }
    DATAMUNGE_TRY(solve(&c));
  }
  return DATAMUNGE_OK;
}

datamunge_stats_SegmentedRegressionOptions datamunge_stats_SegmentedRegressionOptions_default(void) {
  datamunge_stats_SegmentedRegressionOptions o = {1, 2, 5, 100, 1e-8, 1, .95};
  return o;
}

void datamunge_stats_SegmentedRegressionResult_clear(datamunge_stats_SegmentedRegressionResult* r) {
  if (!r) return;
  datamunge_free(r->breakpoints);
  datamunge_free(r->slopes);
  datamunge_free(r->fitted);
  datamunge_free(r->intervals);
  memset(r, 0, sizeof *r);
}

/* Profile of one breakpoint for profile_likelihood_interval. */
typedef struct {
  const Data* d;
  const datamunge_stats_SegmentedRegressionOptions* o;
  Work* w;
  size_t j, spacing;
  double estimate;
  ld baseline;
  const ld* knots;
  Search* restricted;
  ld* trial;
} Profile;

static datamunge_status profile_fn(void* user, double fixed, double* out) {
  Profile* p = (Profile*)user;
  if (fixed == p->estimate) {
    *out = 0.0;
    return DATAMUNGE_OK;
  }
  const Data* d = p->d;
  const size_t count = p->o->breakpoints;
  const ld location =
      clampl_((ld)fixed, d->distinct[(p->j + 1) * p->spacing], d->distinct[d->nd - 1 - (count - p->j) * p->spacing]);
  DATAMUNGE_TRY(search(d, p->o, p->w, 1, p->j, location, p->knots, p->restricted, p->trial));
  if (!p->restricted->converged)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                           "segmented_regression: a breakpoint nuisance fit did not converge");
  const ld change = (p->restricted->ss - p->baseline) / p->baseline;
  if (change < 0 && change >= -64 * DBL_EPSILON) {
    *out = 0.0;
    return DATAMUNGE_OK;
  }
  *out = (double)(-.5L * d->n * log1pl(change));
  return DATAMUNGE_OK;
}

static int stable_less(const double* v, size_t a, size_t b) { return v[b] < v[a]; }

datamunge_status datamunge_stats_segmented_regression(datamunge_cvec_f64 predictor, datamunge_cvec_f64 response,
                                                      const datamunge_stats_SegmentedRegressionOptions* options,
                                                      datamunge_stats_SegmentedRegressionResult* result) {
  memset(result, 0, sizeof *result);
  const datamunge_stats_SegmentedRegressionOptions defaults = datamunge_stats_SegmentedRegressionOptions_default();
  const datamunge_stats_SegmentedRegressionOptions* o = options ? options : &defaults;
  const size_t n = predictor.size, count = o->breakpoints;
  int finite = 1;
  for (size_t i = 0; finite && i < n; ++i) finite = isfinite(VAT(predictor, i));
  for (size_t i = 0; finite && i < response.size; ++i) finite = isfinite(VAT(response, i));
  if (n < 5 || response.size != n || count == 0 || count > (n - 3) / 2 || o->minimum_segment_size < 2 ||
      o->starts == 0 || o->max_sweeps == 0 || !(o->tolerance > 0 && o->tolerance < 1) ||
      !(o->confidence_level > 0 && o->confidence_level < 1) || !finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "segmented_regression: incompatible data or search controls");

  datamunge_status st = DATAMUNGE_OK;
  const size_t cols = count + 2;
  Data d;
  memset(&d, 0, sizeof d);
  Work w;
  memset(&w, 0, sizeof w);
  Search best, restricted;
  memset(&best, 0, sizeof best);
  memset(&restricted, 0, sizeof restricted);
  double* pred = (double*)datamunge_calloc(n, sizeof(double));
  size_t* tmp = (size_t*)datamunge_calloc(n, sizeof(size_t));
  ld* trial = (ld*)datamunge_calloc(count, sizeof(ld));
  d.n = n;
  d.x = (ld*)datamunge_calloc(n, sizeof(ld));
  d.y = (ld*)datamunge_calloc(n, sizeof(ld));
  d.distinct = (ld*)datamunge_calloc(n, sizeof(ld));
  d.order = (size_t*)datamunge_calloc(n, sizeof(size_t));
  w.matrix = (ld*)datamunge_calloc(n * cols, sizeof(ld));
  w.U = (ld*)datamunge_calloc(n * cols, sizeof(ld));
  w.s = (ld*)datamunge_calloc(cols, sizeof(ld));
  w.V = (ld*)datamunge_calloc(cols * cols, sizeof(ld));
  w.beta = (ld*)datamunge_calloc(cols, sizeof(ld));
  w.residuals = (ld*)datamunge_calloc(n, sizeof(ld));
  w.q = (ld*)datamunge_calloc(cols, sizeof(ld));
  w.qa = (ld*)datamunge_calloc(cols, sizeof(ld));
  best.knots = (ld*)datamunge_calloc(count, sizeof(ld));
  best.beta = (ld*)datamunge_calloc(cols, sizeof(ld));
  best.residuals = (ld*)datamunge_calloc(n, sizeof(ld));
  restricted.knots = (ld*)datamunge_calloc(count, sizeof(ld));
  restricted.beta = (ld*)datamunge_calloc(cols, sizeof(ld));
  restricted.residuals = (ld*)datamunge_calloc(n, sizeof(ld));
  if (!pred || !tmp || !trial || !d.x || !d.y || !d.distinct || !d.order || !w.matrix || !w.U || !w.s || !w.V ||
      !w.beta || !w.residuals || !w.q || !w.qa || !best.knots || !best.beta || !best.residuals ||
      !restricted.knots || !restricted.beta || !restricted.residuals) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "segmented_regression: out of memory");
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    pred[i] = VAT(predictor, i);
    d.order[i] = i;
  }
  /* Stable merge sort of row indices by predictor. */
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi) tmp[k++] = stable_less(pred, d.order[a], d.order[b]) ? d.order[b++] : d.order[a++];
      while (a < mid) tmp[k++] = d.order[a++];
      while (b < hi) tmp[k++] = d.order[b++];
    }
    memcpy(d.order, tmp, n * sizeof(size_t));
  }
  d.origin = pred[d.order[0]];
  d.span = (ld)pred[d.order[n - 1]] - d.origin;
  if (!(d.span > 0) || !isfinite(d.span)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "segmented_regression: predictor range must be finite and positive");
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    const ld a = fabsl((ld)VAT(response, i));
    d.response_scale = d.response_scale < a ? a : d.response_scale;
  }
  if (d.response_scale == 0) d.response_scale = 1;
  for (size_t i = 0; i < n; ++i) {
    d.x[i] = ((ld)pred[d.order[i]] - d.origin) / d.span;
    d.y[i] = (ld)VAT(response, d.order[i]) / d.response_scale;
    if (i == 0 || d.x[i] != d.x[i - 1]) d.distinct[d.nd++] = d.x[i];
  }
  const size_t spacing = o->minimum_segment_size - 1;
  if (spacing > (d.nd - 1) / (count + 1)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                         "segmented_regression: too few distinct predictors for segment support");
    goto done;
  }
  if ((st = search(&d, o, &w, 0, 0, 0, NULL, &best, trial)) != DATAMUNGE_OK) goto done;

  result->breakpoints = (double*)datamunge_calloc(count, sizeof(double));
  result->slopes = (double*)datamunge_calloc(count + 1, sizeof(double));
  result->fitted = (double*)datamunge_calloc(n, sizeof(double));
  if (!result->breakpoints || !result->slopes || !result->fitted) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "segmented_regression: out of memory");
    goto done;
  }
  result->breakpoint_count = count;
  result->n = n;
#define OUT(expr, dst)                                    \
  do {                                                    \
    if ((st = output((expr), (dst))) != DATAMUNGE_OK) goto done; \
  } while (0)
  OUT(d.origin, &result->origin);
  OUT(best.beta[0] * d.response_scale, &result->value_at_origin);
  OUT(best.ss * d.response_scale * d.response_scale, &result->residual_sum_squares);
  result->converged = best.converged;
  {
    ld slope = best.beta[1];
    OUT(slope * d.response_scale / d.span, &result->slopes[0]);
    for (size_t j = 0; j < count; ++j) {
      OUT(fmal(best.knots[j], d.span, d.origin), &result->breakpoints[j]);
      slope += best.beta[j + 2];
      OUT(slope * d.response_scale / d.span, &result->slopes[j + 1]);
    }
  }
  for (size_t i = 0; i < n; ++i)
    OUT((d.y[i] - best.residuals[i]) * d.response_scale, &result->fitted[d.order[i]]);
  if (!o->profile_intervals || !best.converged) goto done;
  {
    const ld baseline = best.ss;
    const double floor_ = 16 * DBL_EPSILON;
    if (baseline <= n * floor_ * floor_) {
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR,
                           "segmented_regression: positive residual dispersion is needed for profiling");
      goto done;
    }
    result->intervals = (datamunge_stats_ProfileLikelihoodInterval*)datamunge_calloc(
        count, sizeof(datamunge_stats_ProfileLikelihoodInterval));
    if (!result->intervals) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "segmented_regression: out of memory");
      goto done;
    }
    for (size_t j = 0; j < count; ++j) {
      const double estimate = (double)best.knots[j];
      const double lower = (double)d.distinct[(j + 1) * spacing];
      const double upper = (double)d.distinct[d.nd - 1 - (count - j) * spacing];
      datamunge_stats_ProfileLikelihoodInterval* interval = &result->intervals[j];
      if (lower == upper) {
        OUT(fmal(lower, d.span, d.origin), &interval->lower.value);
        interval->lower.status = DATAMUNGE_STATS_PROFILE_ENDPOINT_PARAMETER_BOUND;
        OUT(fmal(upper, d.span, d.origin), &interval->upper.value);
        interval->upper.status = DATAMUNGE_STATS_PROFILE_ENDPOINT_PARAMETER_BOUND;
        if ((st = datamunge_random_gamma_quantile(o->confidence_level, .5, 2, 1, &interval->likelihood_ratio_cutoff)) !=
            DATAMUNGE_OK)
          goto done;
        result->interval_count = j + 1;
        continue;
      }
      Profile prof = {&d, o, &w, j, spacing, estimate, baseline, best.knots, &restricted, trial};
      const double step = (upper - lower) / 8;
      const datamunge_stats_ProfileLikelihoodOptions popt = {
          o->confidence_level, lower, upper, step < .01 ? step : .01, o->tolerance, 64, 128};
      if ((st = datamunge_stats_profile_likelihood_interval(estimate, profile_fn, &prof, &popt, interval)) !=
          DATAMUNGE_OK)
        goto done;
      OUT(fmal(interval->lower.value, d.span, d.origin), &interval->lower.value);
      OUT(fmal(interval->upper.value, d.span, d.origin), &interval->upper.value);
      result->interval_count = j + 1;
    }
  }
#undef OUT
done:
  datamunge_free(pred);
  datamunge_free(tmp);
  datamunge_free(trial);
  datamunge_free(d.x);
  datamunge_free(d.y);
  datamunge_free(d.distinct);
  datamunge_free(d.order);
  datamunge_free(w.matrix);
  datamunge_free(w.U);
  datamunge_free(w.s);
  datamunge_free(w.V);
  datamunge_free(w.beta);
  datamunge_free(w.residuals);
  datamunge_free(w.q);
  datamunge_free(w.qa);
  datamunge_free(best.knots);
  datamunge_free(best.beta);
  datamunge_free(best.residuals);
  datamunge_free(restricted.knots);
  datamunge_free(restricted.beta);
  datamunge_free(restricted.residuals);
  if (st != DATAMUNGE_OK) datamunge_stats_SegmentedRegressionResult_clear(result);
  return st;
}
