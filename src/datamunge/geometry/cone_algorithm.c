/** @file cone_algorithm.c
 *  @brief One checked planar gap kernel, disk rejection sampling and radial mask diagnostics. */
#include <datamunge/geometry/cone_algorithm.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_geometry_Point2D cone_pt;
typedef datamunge_geometry_ConeDirection cone_dir;

static const long double cone_tau = 2 * 3.141592653589793238462643383279502884L;

#define CONE_FINITE(dst, expr)                                                                         \
  do {                                                                                                 \
    const long double cone_v_ = (expr);                                                                \
    if (!isfinite(cone_v_)) return datamunge_error(DATAMUNGE_OVERFLOW, "cone surface: widened arithmetic overflow"); \
    (dst) = cone_v_;                                                                                   \
  } while (0)

datamunge_geometry_ConeSurfaceLimits datamunge_geometry_ConeSurfaceLimits_default(void) {
  datamunge_geometry_ConeSurfaceLimits l;
  l.max_pair_visits = 10000000;
  l.max_directions = 1000000;
  return l;
}

static datamunge_status cone_validate(const cone_pt* pts, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(pts[i].x) || !isfinite(pts[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cone surface: coordinates must be finite");
  return DATAMUNGE_OK;
}

static datamunge_status cone_count(size_t* value) {
  if (*value == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "cone surface: counter overflow");
  ++*value;
  return DATAMUNGE_OK;
}

static int cone_dir_cmp(const void* x, const void* y) {
  const cone_dir* a = (const cone_dir*)x;
  const cone_dir* b = (const cone_dir*)y;
  if (a->angle < b->angle) return -1;
  if (b->angle < a->angle) return 1;
  return a->index < b->index ? -1 : a->index > b->index ? 1 : 0;
}

static datamunge_status cone_consider(datamunge_geometry_ConePointSummary* point, const cone_dir* from,
                                      const cone_dir* to, long double gap, datamunge_geometry_ConeSurfaceWork* work) {
  DATAMUNGE_TRY(cone_count(&work->gap_tests));
  gap = gap < 0 ? 0 : gap; /* std::clamp(gap, 0, tau) = min(max(gap, 0), tau) */
  gap = cone_tau < gap ? cone_tau : gap;
  if (gap > point->largest_gap) {
    point->largest_gap = gap;
    point->gap_start = from->angle;
    point->gap_from = from->index;
    point->gap_to = to->index;
  }
  return DATAMUNGE_OK;
}

typedef struct cone_buf {
  cone_dir* v;
  size_t n, cap;
} cone_buf;

static datamunge_status cone_push(cone_buf* b, const cone_dir* d) {
  if (b->n == b->cap) {
    const size_t cap = b->cap ? b->cap * 2 : 16;
    cone_dir* grown = (cone_dir*)datamunge_realloc(b->v, cap * sizeof *grown);
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "cone surface: out of memory");
    b->v = grown;
    b->cap = cap;
  }
  b->v[b->n++] = *d;
  return DATAMUNGE_OK;
}

void datamunge_geometry_ConeSurfaceAnalysis_free(datamunge_geometry_ConeSurfaceAnalysis* analysis) {
  if (!analysis) return;
  datamunge_free(analysis->surface);
  datamunge_free(analysis->points);
  memset(analysis, 0, sizeof *analysis);
}

void datamunge_geometry_ConeSurfaceTrace_free(datamunge_geometry_ConeSurfaceTrace* trace) {
  if (!trace) return;
  datamunge_geometry_ConeSurfaceAnalysis_free(&trace->analysis);
  datamunge_free(trace->directions);
  datamunge_free(trace->direction_offsets);
  memset(trace, 0, sizeof *trace);
}

/* Shared kernel: inspect retains summaries, out_trace (non-NULL) also retains directions. */
static datamunge_status cone_kernel(const cone_pt* pts, size_t n, double radius, long double threshold,
                                    datamunge_geometry_ConeSurfaceLimits limits, int inspect,
                                    datamunge_geometry_ConeSurfaceAnalysis* analysis, cone_buf* all,
                                    size_t** offsets_out, cone_buf* directions) {
  datamunge_geometry_ConeSurfaceWork* work = &analysis->work;
  const int record = offsets_out != NULL;
  size_t* offsets = NULL;
  DATAMUNGE_TRY(cone_validate(pts, n));
  work->validated_points = n;
  if (!isfinite(radius) || !(radius > 0) || !isfinite(threshold) || !(threshold > 0) || threshold > cone_tau)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "cone surface: require positive finite radius and angle in (0,2pi]");
  size_t planned = 0;
  if (n >= 2) {
    if (n - 1 > SIZE_MAX / n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cone surface: complete pair count overflow");
    planned = n * (n - 1);
  }
  if (limits.max_pair_visits && planned > limits.max_pair_visits)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cone surface: complete pair-work cap");
  analysis->surface = (char*)datamunge_calloc(n ? n : 1, 1);
  if (!analysis->surface) return datamunge_error(DATAMUNGE_NO_MEMORY, "cone surface: out of memory");
  analysis->point_count = n;
  if (inspect) {
    analysis->points =
        (datamunge_geometry_ConePointSummary*)datamunge_calloc(n ? n : 1, sizeof(datamunge_geometry_ConePointSummary));
    if (!analysis->points) return datamunge_error(DATAMUNGE_NO_MEMORY, "cone surface: out of memory");
  }
  if (record) {
    offsets = *offsets_out = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
    if (!offsets) return datamunge_error(DATAMUNGE_NO_MEMORY, "cone surface: out of memory");
  }
  for (size_t i = 0; i < n; ++i) {
    directions->n = 0;
    datamunge_geometry_ConePointSummary point;
    memset(&point, 0, sizeof point);
    point.index = i;
    point.point = pts[i];
    point.gap_from = point.gap_to = n;
    point.largest_gap = cone_tau;
    for (size_t j = 0; j < n; ++j) {
      if (i == j) continue;
      DATAMUNGE_TRY(cone_count(&work->pair_visits));
      long double dx, dy;
      CONE_FINITE(dx, (long double)pts[j].x - pts[i].x);
      CONE_FINITE(dy, (long double)pts[j].y - pts[i].y);
      if (dx == 0 && dy == 0) {
        ++point.coincident;
        DATAMUNGE_TRY(cone_count(&work->coincident_visits));
        continue;
      }
      DATAMUNGE_TRY(cone_count(&work->distance_evaluations));
      long double distance;
      CONE_FINITE(distance, hypotl(dx, dy));
      if (distance <= radius) {
        if (record && limits.max_directions && work->angle_evaluations >= limits.max_directions)
          return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cone surface: actual direction-record cap");
        DATAMUNGE_TRY(cone_count(&work->angle_evaluations));
        cone_dir d;
        d.index = j;
        d.point = pts[j];
        d.distance = distance;
        CONE_FINITE(d.angle, atan2l(dy, dx));
        DATAMUNGE_TRY(cone_push(directions, &d));
      }
    }
    point.neighbors = directions->n;
    point.insufficient = point.neighbors < 2;
    cone_dir* dv = directions->v;
    if (point.neighbors == 1) {
      point.gap_start = dv[0].angle;
      point.gap_from = point.gap_to = dv[0].index;
    } else if (point.neighbors >= 2) {
      DATAMUNGE_TRY(cone_count(&work->sort_calls));
      /* (angle, index) keys are unique, so any sort gives std::sort's order. */
      qsort(dv, directions->n, sizeof(cone_dir), cone_dir_cmp);
      point.largest_gap = 0;
      for (size_t k = 1; k < directions->n; ++k)
        DATAMUNGE_TRY(cone_consider(&point, &dv[k - 1], &dv[k], dv[k].angle - dv[k - 1].angle, work));
      const size_t last = directions->n - 1;
      DATAMUNGE_TRY(cone_consider(&point, &dv[last], &dv[0], cone_tau - (dv[last].angle - dv[0].angle), work));
    }
    point.surface = point.largest_gap >= threshold;
    analysis->surface[i] = point.surface ? 1 : 0;
    if (inspect) analysis->points[i] = point;
    if (record) {
      offsets[i] = all->n;
      for (size_t k = 0; k < directions->n; ++k) DATAMUNGE_TRY(cone_push(all, &dv[k]));
    }
  }
  if (record) offsets[n] = all->n;
  return DATAMUNGE_OK;
}

static datamunge_status cone_run(const cone_pt* pts, size_t n, double radius, long double threshold,
                                 datamunge_geometry_ConeSurfaceLimits limits, int inspect,
                                 datamunge_geometry_ConeSurfaceAnalysis* analysis,
                                 datamunge_geometry_ConeSurfaceTrace* trace) {
  cone_buf directions = {NULL, 0, 0}, all = {NULL, 0, 0};
  size_t* offsets = NULL;
  datamunge_status st = DATAMUNGE_OK;
  st = cone_kernel(pts, n, radius, threshold, limits, inspect, analysis, &all, trace ? &offsets : NULL, &directions);
  datamunge_free(directions.v);
  if (st != DATAMUNGE_OK) {
    datamunge_free(all.v);
    datamunge_free(offsets);
    datamunge_geometry_ConeSurfaceAnalysis_free(analysis);
    return st;
  }
  if (trace) {
    trace->directions = all.v;
    trace->direction_offsets = offsets;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_cone_surface_points(const datamunge_geometry_Point2D* pts, size_t n,
                                                        double radius, double gap_threshold, char** mask) {
  *mask = NULL;
  datamunge_geometry_ConeSurfaceAnalysis a;
  memset(&a, 0, sizeof a);
  const datamunge_geometry_ConeSurfaceLimits none = {0, 0};
  DATAMUNGE_TRY(cone_run(pts, n, radius, gap_threshold, none, 0, &a, NULL));
  *mask = a.surface;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_cone_surface_analyze(const datamunge_geometry_Point2D* pts, size_t n,
                                                         double radius, long double gap_threshold,
                                                         const datamunge_geometry_ConeSurfaceLimits* limits,
                                                         datamunge_geometry_ConeSurfaceAnalysis* out) {
  memset(out, 0, sizeof *out);
  const datamunge_geometry_ConeSurfaceLimits l = limits ? *limits : datamunge_geometry_ConeSurfaceLimits_default();
  return cone_run(pts, n, radius, gap_threshold, l, 1, out, NULL);
}

datamunge_status datamunge_geometry_cone_surface_trace(const datamunge_geometry_Point2D* pts, size_t n,
                                                       double radius, long double gap_threshold,
                                                       const datamunge_geometry_ConeSurfaceLimits* limits,
                                                       datamunge_geometry_ConeSurfaceTrace* out) {
  memset(out, 0, sizeof *out);
  const datamunge_geometry_ConeSurfaceLimits l = limits ? *limits : datamunge_geometry_ConeSurfaceLimits_default();
  return cone_run(pts, n, radius, gap_threshold, l, 1, &out->analysis, out);
}

datamunge_status datamunge_geometry_sample_disk_candidates(size_t trials, double radius, uint32_t seed,
                                                           size_t max_trials, datamunge_geometry_Point2D** out,
                                                           size_t* count) {
  *out = NULL;
  *count = 0;
  if (!isfinite(radius) || !(radius > 0) || 2 * (long double)radius > DBL_MAX || !max_trials)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "disk candidates: invalid radius, interval width or trial cap");
  if (trials > max_trials) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "disk candidates: complete trial cap");
  cone_pt* points = (cone_pt*)datamunge_calloc(trials ? trials : 1, sizeof(cone_pt));
  if (!points) return datamunge_error(DATAMUNGE_NO_MEMORY, "disk candidates: out of memory");
  datamunge_random_MersenneTwister32 engine;
  datamunge_random_MersenneTwister32_seed(&engine, seed);
  datamunge_random_Source source = datamunge_random_MersenneTwister32_source(&engine);
  size_t kept = 0;
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < trials && st == DATAMUNGE_OK; ++i) {
    double x = 0, y = 0;
    st = datamunge_random_uniform(&source, -radius, radius, &x);
    if (st == DATAMUNGE_OK) st = datamunge_random_uniform(&source, -radius, radius, &y);
    if (st != DATAMUNGE_OK) break;
    if (!isfinite(x) || !isfinite(y)) {
      st = datamunge_error(DATAMUNGE_OVERFLOW, "cone surface: widened arithmetic overflow");
      break;
    }
    const long double lx = x, ly = y;
    const long double h = hypotl(lx, ly);
    if (!isfinite(h)) {
      st = datamunge_error(DATAMUNGE_OVERFLOW, "cone surface: widened arithmetic overflow");
      break;
    }
    if (h <= radius) {
      points[kept].x = x;
      points[kept].y = y;
      ++kept;
    }
  }
  if (st != DATAMUNGE_OK) {
    datamunge_free(points);
    return st;
  }
  *out = points;
  *count = kept;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_radial_flag_summary(const datamunge_geometry_Point2D* pts, size_t n,
                                                        const char* flags, size_t flag_count, double inner_radius,
                                                        double outer_radius, datamunge_geometry_Point2D center,
                                                        datamunge_geometry_RadialFlagSummary* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(cone_validate(pts, n));
  if (!isfinite(center.x) || !isfinite(center.y) || !isfinite(inner_radius) || !isfinite(outer_radius) ||
      inner_radius < 0 || outer_radius < inner_radius || flag_count != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "radial flags: invalid centre, cutoffs or mask length");
  for (size_t i = 0; i < flag_count; ++i)
    if (flags[i] != 0 && flags[i] != 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "radial flags: mask must contain only zero/one");
  datamunge_geometry_RadialFlagSummary r;
  memset(&r, 0, sizeof r);
  r.point_count = n;
  for (size_t i = 0; i < n; ++i) {
    long double dx, dy, radius;
    CONE_FINITE(dx, (long double)pts[i].x - center.x);
    CONE_FINITE(dy, (long double)pts[i].y - center.y);
    CONE_FINITE(radius, hypotl(dx, dy));
    const bool inner = radius < inner_radius, outer = radius > outer_radius;
    if (inner) ++r.inner_points;
    if (outer) ++r.outer_points;
    if (flags[i]) {
      ++r.flagged_points;
      if (inner) ++r.inner_flagged;
      if (outer) ++r.outer_flagged;
      if (!r.has_flagged) {
        r.min_flagged_radius = r.max_flagged_radius = radius;
        r.has_flagged = true;
      } else {
        r.min_flagged_radius = radius < r.min_flagged_radius ? radius : r.min_flagged_radius;
        r.max_flagged_radius = r.max_flagged_radius < radius ? radius : r.max_flagged_radius;
      }
    }
  }
  *out = r;
  return DATAMUNGE_OK;
}
