/** @file ramer_douglas_peucker.c
 *  @brief Iterative finite-segment RDP producer (see ramer_douglas_peucker.h). */
#include <datamunge/algorithms/ramer_douglas_peucker.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status rdp_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "RDP: out of memory"); }

static datamunge_status rdp_validate(double x, double y) {
  if (!isfinite(x) || !isfinite(y)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RDP: nonfinite coordinate");
  return DATAMUNGE_OK;
}

/** @brief Segment distance of validated points. */
static datamunge_status rdp_distance(double px_, double py_, double ax, double ay, double bx, double by,
                                     double* out) {
  const long double dx = (long double)bx - ax, dy = (long double)by - ay, px = (long double)px_ - ax,
                    py = (long double)py_ - ay;
  const long double len = hypotl(dx, dy);
  long double t = 0;
  if (len > 0) {
    const long double v = (px * (dx / len) + py * (dy / len)) / len;
    t = v < 0.L ? 0.L : (1.L < v ? 1.L : v); /* std::clamp(v, 0, 1) */
  }
  const double d = (double)hypotl(px - t * dx, py - t * dy);
  if (!isfinite(d)) return datamunge_error(DATAMUNGE_OVERFLOW, "RDP: distance outside double range");
  *out = d;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_rdp_segment_distance(double px, double py, double ax, double ay, double bx,
                                                           double by, double* out) {
  DATAMUNGE_TRY(rdp_validate(px, py));
  DATAMUNGE_TRY(rdp_validate(ax, ay));
  DATAMUNGE_TRY(rdp_validate(bx, by));
  return rdp_distance(px, py, ax, ay, bx, by, out);
}

void datamunge_algorithms_RDPResult_free(datamunge_algorithms_RDPResult* result) {
  if (!result) return;
  datamunge_free(result->points);
  datamunge_free(result->indices);
  datamunge_free(result->steps);
  memset(result, 0, sizeof *result);
}

static datamunge_status rdp_grow(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t grow = *cap ? *cap : 16;
  while (grow < need) {
    if (grow > SIZE_MAX / 2) return rdp_oom();
    grow *= 2;
  }
  if (grow > SIZE_MAX / elem) return rdp_oom();
  void* q = datamunge_realloc(*p, grow * elem);
  if (!q) return rdp_oom();
  *p = q;
  *cap = grow;
  return DATAMUNGE_OK;
}

typedef struct rdp_range {
  size_t lo, hi;
} rdp_range;

static datamunge_status rdp_solve(const double* pts, size_t n, double epsilon, const datamunge_algorithms_RDPOptions* o,
                                  bool capture, datamunge_algorithms_RDPResult* r, char* keep, rdp_range** pending,
                                  size_t* pending_cap) {
  size_t top = 0, step_cap = 0;
  keep[0] = keep[n - 1] = 1;
  DATAMUNGE_TRY(rdp_grow((void**)pending, pending_cap, 1, sizeof **pending));
  (*pending)[top++] = (rdp_range){0, n - 1};
  while (top) {
    const rdp_range cur = (*pending)[--top];
    const size_t lo = cur.lo, hi = cur.hi;
    if (hi - lo < 2) continue;
    if (capture && o->max_trace_entries && r->step_count >= o->max_trace_entries)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RDP: history policy");
    double best = 0;
    size_t far = lo;
    for (size_t i = lo + 1; i < hi; ++i) {
      if (r->distance_tests == SIZE_MAX || (o->max_distance_tests && r->distance_tests >= o->max_distance_tests))
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RDP: distance policy");
      ++r->distance_tests;
      double d = 0;
      DATAMUNGE_TRY(rdp_distance(pts[2 * i], pts[2 * i + 1], pts[2 * lo], pts[2 * lo + 1], pts[2 * hi],
                                 pts[2 * hi + 1], &d));
      if (d > best) {
        best = d;
        far = i;
      }
    }
    const bool split = best > epsilon;
    if (capture) {
      DATAMUNGE_TRY(rdp_grow((void**)&r->steps, &step_cap, r->step_count + 1, sizeof *r->steps));
      r->steps[r->step_count++] = (datamunge_algorithms_RDPStep){lo, hi, far, best, split};
    }
    if (split) {
      keep[far] = 1;
      DATAMUNGE_TRY(rdp_grow((void**)pending, pending_cap, top + 2, sizeof **pending));
      (*pending)[top++] = (rdp_range){far, hi};
      (*pending)[top++] = (rdp_range){lo, far};
    } else if (r->max_segment_error < best) {
      r->max_segment_error = best; /* std::max(error, best) */
    }
  }
  size_t count = 0;
  for (size_t i = 0; i < n; ++i) count += keep[i] != 0;
  r->points = (double*)datamunge_alloc(2 * count * sizeof(double));
  r->indices = (size_t*)datamunge_alloc(count * sizeof(size_t));
  if (!r->points || !r->indices) return rdp_oom();
  for (size_t i = 0; i < n; ++i)
    if (keep[i]) {
      r->points[2 * r->count] = pts[2 * i];
      r->points[2 * r->count + 1] = pts[2 * i + 1];
      r->indices[r->count++] = i;
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_ramer_douglas_peucker_run(const double* points, size_t n, double epsilon,
                                                                const datamunge_algorithms_RDPOptions* options,
                                                                bool capture, datamunge_algorithms_RDPResult* out) {
  memset(out, 0, sizeof *out);
  if (!isfinite(epsilon) || epsilon < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RDP: invalid tolerance");
  if (options->max_points && n > options->max_points) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RDP: point policy");
  for (size_t i = 0; i < n; ++i) DATAMUNGE_TRY(rdp_validate(points[2 * i], points[2 * i + 1]));
  if (n == 0) return DATAMUNGE_OK;
  char* keep = (char*)datamunge_calloc(n, 1);
  if (!keep) return rdp_oom();
  rdp_range* pending = NULL;
  size_t pending_cap = 0;
  const datamunge_status st = rdp_solve(points, n, epsilon, options, capture, out, keep, &pending, &pending_cap);
  datamunge_free(keep);
  datamunge_free(pending);
  if (st != DATAMUNGE_OK) datamunge_algorithms_RDPResult_free(out);
  return st;
}

datamunge_status datamunge_algorithms_rdp_waveform(size_t count, double step, size_t max_points, double** out) {
  *out = NULL;
  if (!isfinite(step) || step <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rdp_waveform: invalid step");
  if (max_points && count > max_points) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "rdp_waveform: allocation policy");
  if (count == 0) return DATAMUNGE_OK;
  if (count > SIZE_MAX / (2 * sizeof(double))) return rdp_oom();
  double* p = (double*)datamunge_alloc(2 * count * sizeof(double));
  if (!p) return rdp_oom();
  for (size_t i = 0; i < count; ++i) {
    const double x = (double)i * step;
    if (!isfinite(x) || !isfinite(3.1 * x)) {
      datamunge_free(p);
      return datamunge_error(DATAMUNGE_OVERFLOW, "rdp_waveform: nonfinite argument");
    }
    p[2 * i] = x;
    p[2 * i + 1] = sin(x) + 0.3 * sin(3.1 * x);
  }
  *out = p;
  return DATAMUNGE_OK;
}
