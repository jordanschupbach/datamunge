/** @file icp.c
 *  @brief Checked planar ICP producer with optional step capture. */
#include <datamunge/geometry/icp.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_geometry_Point2D icp_pt;

#define ICP_CHK(dst, expr)                                                          \
  do {                                                                              \
    const double icp_v_ = (expr);                                                   \
    if (!isfinite(icp_v_)) return datamunge_error(DATAMUNGE_OVERFLOW, "ICP nonfinite arithmetic"); \
    (dst) = icp_v_;                                                                 \
  } while (0)

static datamunge_status icp_count(size_t* count) {
  if (*count == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ICP work count");
  ++*count;
  return DATAMUNGE_OK;
}

static datamunge_status icp_d2(icp_pt p, icp_pt q, double* out) {
  double dx, dy;
  ICP_CHK(dx, p.x - q.x);
  ICP_CHK(dy, p.y - q.y);
  ICP_CHK(*out, dx * dx + dy * dy);
  return DATAMUNGE_OK;
}

static datamunge_status icp_validate(const icp_pt* source, size_t ns, const icp_pt* target, size_t nt, int max_iters,
                                     double tol, datamunge_geometry_IcpOptions o) {
  if (max_iters < 0 || !isfinite(tol) || tol < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICP budget/tolerance");
  if (ns > SIZE_MAX - nt) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ICP input count");
  if (o.max_points && ns + nt > o.max_points) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ICP complete point cap");
  for (size_t i = 0; i < ns; ++i)
    if (!isfinite(source[i].x) || !isfinite(source[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICP finite points required");
  for (size_t i = 0; i < nt; ++i)
    if (!isfinite(target[i].x) || !isfinite(target[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICP finite points required");
  return DATAMUNGE_OK;
}

/* First-nearest matches (strict less, ascending target order) and the directed RMSE. */
static datamunge_status icp_nearest(const icp_pt* current, size_t n, const icp_pt* target, size_t nt, size_t* counter,
                                    size_t* indices, icp_pt* matched, double* rmse) {
  double sse = 0;
  for (size_t i = 0; i < n; ++i) {
    double best = INFINITY;
    size_t bj = 0;
    for (size_t j = 0; j < nt; ++j) {
      DATAMUNGE_TRY(icp_count(counter));
      double d = 0;
      DATAMUNGE_TRY(icp_d2(current[i], target[j], &d));
      if (d < best) {
        best = d;
        bj = j;
      }
    }
    if (indices) indices[i] = bj;
    if (matched) matched[i] = target[bj];
    ICP_CHK(sse, sse + best);
  }
  ICP_CHK(*rmse, sqrt(sse / (double)n));
  return DATAMUNGE_OK;
}

static void icp_step_free(datamunge_geometry_IcpStep* s) {
  datamunge_free(s->before);
  datamunge_free(s->target_indices);
  datamunge_free(s->after);
}

void datamunge_geometry_IcpRun_free(datamunge_geometry_IcpRun* run) {
  if (!run) return;
  datamunge_free(run->aligned);
  run->aligned = NULL;
  run->aligned_count = 0;
}

void datamunge_geometry_IcpTrace_free(datamunge_geometry_IcpTrace* trace) {
  if (!trace) return;
  datamunge_geometry_IcpRun_free(&trace->run);
  for (size_t i = 0; i < trace->step_count; ++i) icp_step_free(&trace->steps[i]);
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}

typedef struct icp_work_arrays {
  icp_pt* match;
  size_t* indices;
} icp_work_arrays;

static datamunge_status icp_execute(const icp_pt* source, size_t n, const icp_pt* target, size_t nt, int max_iters,
                                    double tol, datamunge_geometry_IcpOptions options, datamunge_geometry_IcpRun* out,
                                    datamunge_geometry_IcpTrace* trace, icp_work_arrays* w) {
  size_t step_cap = 0;
  out->stop = DATAMUNGE_GEOMETRY_ICP_ITERATION_LIMIT;
  out->aligned = (icp_pt*)datamunge_calloc(n ? n : 1, sizeof(icp_pt));
  if (!out->aligned) return datamunge_error(DATAMUNGE_NO_MEMORY, "ICP: out of memory");
  if (n) memcpy(out->aligned, source, n * sizeof(icp_pt));
  out->aligned_count = n;
  if (n == 0 || nt == 0) {
    out->stop = DATAMUNGE_GEOMETRY_ICP_EMPTY_CLOUD;
    return DATAMUNGE_OK;
  }
  w->match = (icp_pt*)datamunge_calloc(n, sizeof(icp_pt));
  w->indices = (size_t*)datamunge_calloc(n, sizeof(size_t));
  if (!w->match || !w->indices) return datamunge_error(DATAMUNGE_NO_MEMORY, "ICP: out of memory");
  icp_pt* aligned = out->aligned;
  double previous = INFINITY;
  size_t units = 0;
  for (int iter = 0; iter < max_iters; ++iter) {
    datamunge_geometry_IcpStep* step = NULL;
    if (trace) {
      if (n > (SIZE_MAX - 1) / 5) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ICP history dimensions");
      const size_t next = 1 + 5 * n;
      if (units > SIZE_MAX - next || (options.max_history_entries && next > options.max_history_entries - units))
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ICP complete history cap");
      units += next;
      if (trace->step_count == step_cap) {
        const size_t cap = step_cap ? step_cap * 2 : 8;
        datamunge_geometry_IcpStep* grown =
            (datamunge_geometry_IcpStep*)datamunge_realloc(trace->steps, cap * sizeof *grown);
        if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "ICP: out of memory");
        trace->steps = grown;
        step_cap = cap;
      }
      step = &trace->steps[trace->step_count];
      memset(step, 0, sizeof *step);
      ++trace->step_count; /* owned from here on, so a failure frees it */
      step->before = (icp_pt*)datamunge_calloc(n, sizeof(icp_pt));
      step->after = (icp_pt*)datamunge_calloc(n, sizeof(icp_pt));
      step->target_indices = (size_t*)datamunge_calloc(n, sizeof(size_t));
      if (!step->before || !step->after || !step->target_indices)
        return datamunge_error(DATAMUNGE_NO_MEMORY, "ICP: out of memory");
      memcpy(step->before, aligned, n * sizeof(icp_pt));
    }
    double rmse = 0;
    DATAMUNGE_TRY(icp_nearest(aligned, n, target, nt, &out->work.distance_evaluations, w->indices, w->match, &rmse));
    icp_pt cc = {0, 0}, cq = {0, 0};
    for (size_t i = 0; i < n; ++i) {
      ICP_CHK(cc.x, cc.x + aligned[i].x);
      ICP_CHK(cc.y, cc.y + aligned[i].y);
      ICP_CHK(cq.x, cq.x + w->match[i].x);
      ICP_CHK(cq.y, cq.y + w->match[i].y);
    }
    const double inv = 1. / (double)n;
    cc.x *= inv;
    cc.y *= inv;
    cq.x *= inv;
    cq.y *= inv;
    double a = 0, b = 0;
    for (size_t i = 0; i < n; ++i) {
      double px, py, qx, qy, t;
      ICP_CHK(px, aligned[i].x - cc.x);
      ICP_CHK(py, aligned[i].y - cc.y);
      ICP_CHK(qx, w->match[i].x - cq.x);
      ICP_CHK(qy, w->match[i].y - cq.y);
      ICP_CHK(t, px * qx + py * qy);
      ICP_CHK(a, a + t);
      ICP_CHK(t, px * qy - py * qx);
      ICP_CHK(b, b + t);
    }
    double theta;
    ICP_CHK(theta, atan2(b, a));
    const double cs = cos(theta), sn = sin(theta);
    icp_pt dt;
    ICP_CHK(dt.x, cq.x - (cs * cc.x - sn * cc.y));
    ICP_CHK(dt.y, cq.y - (sn * cc.x + cs * cc.y));
    for (size_t i = 0; i < n; ++i) {
      double x, y;
      ICP_CHK(x, cs * aligned[i].x - sn * aligned[i].y + dt.x);
      ICP_CHK(y, sn * aligned[i].x + cs * aligned[i].y + dt.y);
      aligned[i].x = x;
      aligned[i].y = y;
      DATAMUNGE_TRY(icp_count(&out->work.point_updates));
    }
    datamunge_geometry_IcpResult* r = &out->result;
    ICP_CHK(r->angle, r->angle + theta);
    {
      double tx, ty;
      ICP_CHK(tx, cs * r->translation.x - sn * r->translation.y + dt.x);
      ICP_CHK(ty, sn * r->translation.x + cs * r->translation.y + dt.y);
      r->translation.x = tx;
      r->translation.y = ty;
    }
    r->iterations = iter + 1;
    if (trace) {
      double fixed = 0;
      for (size_t i = 0; i < n; ++i) {
        DATAMUNGE_TRY(icp_count(&out->work.diagnostic_distance_evaluations));
        double d = 0;
        DATAMUNGE_TRY(icp_d2(aligned[i], w->match[i], &d));
        ICP_CHK(fixed, fixed + d);
      }
      ICP_CHK(step->post_fixed_rmse, sqrt(fixed / (double)n));
      DATAMUNGE_TRY(icp_nearest(aligned, n, target, nt, &out->work.diagnostic_distance_evaluations, NULL, NULL,
                                &step->post_nearest_rmse));
      step->pre_rmse = rmse;
      memcpy(step->after, aligned, n * sizeof(icp_pt));
      memcpy(step->target_indices, w->indices, n * sizeof(size_t));
      step->incremental_angle = theta;
      step->incremental_translation = dt;
      r->rmse = step->post_nearest_rmse;
      step->pose = *r;
    }
    if (fabs(previous - rmse) < tol) {
      out->stop = DATAMUNGE_GEOMETRY_ICP_PRE_UPDATE_PLATEAU;
      break;
    }
    previous = rmse;
  }
  if (!trace || trace->step_count == 0)
    DATAMUNGE_TRY(icp_nearest(aligned, n, target, nt, &out->work.diagnostic_distance_evaluations, NULL, NULL,
                              &out->result.rmse));
  return DATAMUNGE_OK;
}

static datamunge_status icp_common(const icp_pt* source, size_t ns, const icp_pt* target, size_t nt, int max_iters,
                                   double tol, const datamunge_geometry_IcpOptions* options,
                                   datamunge_geometry_IcpRun* run, datamunge_geometry_IcpTrace* trace) {
  datamunge_geometry_IcpOptions o;
  if (options)
    o = *options;
  else {
    o.max_points = 0;
    o.max_history_entries = 0;
  }
  DATAMUNGE_TRY(icp_validate(source, ns, target, nt, max_iters, tol, o));
  icp_work_arrays w = {NULL, NULL};
  const datamunge_status st = icp_execute(source, ns, target, nt, max_iters, tol, o, run, trace, &w);
  datamunge_free(w.match);
  datamunge_free(w.indices);
  return st;
}

datamunge_status datamunge_geometry_icp_run(const datamunge_geometry_Point2D* source, size_t ns,
                                            const datamunge_geometry_Point2D* target, size_t nt, int max_iters,
                                            double tol, const datamunge_geometry_IcpOptions* options,
                                            datamunge_geometry_IcpRun* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status st = icp_common(source, ns, target, nt, max_iters, tol, options, out, NULL);
  if (st != DATAMUNGE_OK) {
    datamunge_geometry_IcpRun_free(out);
    memset(out, 0, sizeof *out);
  }
  return st;
}

datamunge_status datamunge_geometry_icp_trace(const datamunge_geometry_Point2D* source, size_t ns,
                                              const datamunge_geometry_Point2D* target, size_t nt, int max_iters,
                                              double tol, const datamunge_geometry_IcpOptions* options,
                                              datamunge_geometry_IcpTrace* out) {
  memset(out, 0, sizeof *out);
  out->point_count = ns;
  const datamunge_status st = icp_common(source, ns, target, nt, max_iters, tol, options, &out->run, out);
  if (st != DATAMUNGE_OK) datamunge_geometry_IcpTrace_free(out);
  return st;
}
