/** @file tail_index_plots.c
 *  @brief Tail-index paths with bands (C port of the C++ plot_tail_index()). */

#include <datamunge/stats/tail_index_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/chart_layers.h>

#include "detail/model_plot_helpers.h"

#include <math.h>

/* One method's finite estimates: k, estimate, lower and upper (one allocation). */
typedef struct path {
  datamunge_stats_TailIndexMethod method;
  double *k, *e, *l, *u;
  size_t n;
} path;

/* libstdc++ std::clamp(v, lo, hi) = min(max(v, lo), hi). */
static double clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

datamunge_status datamunge_stats_plot_tail_index(datamunge_plot_PlotBuilder* p, const double* data, size_t n,
                                                size_t k_min, size_t k_max,
                                                const datamunge_stats_TailIndexMethod* methods, size_t n_methods,
                                                double confidence, double reference) {
  static const datamunge_plot_RGB blue = DATAMUNGE_STATS_PLOT_BLUE, red = DATAMUNGE_STATS_PLOT_RED,
                                  grey = DATAMUNGE_STATS_PLOT_GREY, ink = DATAMUNGE_STATS_PLOT_INK;
  path* paths;
  size_t npaths = 0, m, i;
  double lo = 1e300, hi = -1e300, ylo, yhi;
  double* seg = NULL;
  datamunge_status st = DATAMUNGE_OK;
  char sub[256];
  if (n_methods == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_tail_index: need at least one method");
  paths = (path*)datamunge_calloc(n_methods, sizeof *paths);
  if (!paths) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_tail_index: out of memory");
#define CHECK(expr)                    \
  do {                                 \
    st = (expr);                       \
    if (st != DATAMUNGE_OK) goto done; \
  } while (0)
  for (m = 0; m < n_methods; ++m) {
    const datamunge_stats_TailIndexMethod method = methods[m];
    datamunge_stats_TailIndexEstimate* r = NULL;
    size_t top = k_max, count = 0, j;
    path* q = &paths[npaths];
    bool pick;
    if (method == DATAMUNGE_STATS_TAIL_INDEX_PICKANDS) top = n / 4 < k_max ? n / 4 : k_max;
    if (top < k_min) continue;
    CHECK(datamunge_stats_tail_index_path(data, n, method, k_min, top, confidence, &r, &count));
    q->method = method;
    q->k = (double*)datamunge_alloc((count ? 4 * count : 1) * sizeof(double));
    if (!q->k) {
      datamunge_free(r);
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_tail_index: out of memory");
      goto done;
    }
    q->e = q->k + count, q->l = q->e + count, q->u = q->l + count, q->n = 0;
    for (j = 0; j < count; ++j)
      if (isfinite(r[j].estimate)) {
        q->k[q->n] = (double)r[j].k, q->e[q->n] = r[j].estimate;
        q->l[q->n] = isfinite(r[j].lower) ? r[j].lower : r[j].estimate;
        q->u[q->n] = isfinite(r[j].upper) ? r[j].upper : r[j].estimate;
        ++q->n;
      }
    datamunge_free(r);
    if (q->n < 2) {
      datamunge_free(q->k);
      q->k = NULL;
      continue;
    }
    /* Pickands bands are very wide; only its estimates set the axis. */
    pick = method == DATAMUNGE_STATS_TAIL_INDEX_PICKANDS;
    for (i = 0; i < q->n; ++i) {
      const double a = pick ? q->e[i] : q->l[i], b = pick ? q->e[i] : q->u[i];
      lo = a < lo ? a : lo, hi = hi < b ? b : hi;
    }
    ++npaths;
  }
  if (!(hi > lo)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_tail_index: no estimates in the k range");
    goto done;
  }
  if (isfinite(reference)) lo = reference < lo ? reference : lo, hi = hi < reference ? reference : hi;
  ylo = lo - 0.1 * (hi - lo), yhi = hi + 0.3 * (hi - lo);
  for (m = 0; m < npaths; ++m) {
    path* q = &paths[m];
    const datamunge_stats_TailIndexMethod method = q->method;
    const bool hill = method == DATAMUNGE_STATS_TAIL_INDEX_HILL, moment = method == DATAMUNGE_STATS_TAIL_INDEX_MOMENT;
    const datamunge_plot_RGB c = hill ? blue : moment ? red : grey;
    datamunge_plot_RGB band = c;
    for (i = 0; i < q->n; ++i) q->l[i] = clamp(q->l[i], ylo, yhi);
    for (i = 0; i < q->n; ++i) q->u[i] = clamp(q->u[i], ylo, yhi);
    band.alpha = method == DATAMUNGE_STATS_TAIL_INDEX_PICKANDS ? 0.10 : 0.16;
    CHECK(datamunge_plot_ribbon(p, q->k, q->n, q->l, q->n, q->u, q->n, band));
    CHECK(datamunge_plot_line(p, q->k, q->n, q->e, q->n,
                              datamunge_text_of(hill ? "Hill" : moment ? "moment" : "Pickands"), c, hill ? 2.4 : 1.8));
  }
  if (isfinite(reference)) {
    const double kmin = (double)k_min, kmax = (double)k_max, step = (kmax - kmin) / 40.0;
    size_t ns = 0, cap = 0;
    double x;
    for (x = kmin; x < kmax; x += 2 * step) {
      if (ns == cap) {
        const size_t nc = cap ? 2 * cap : 32;
        double* grown = (double*)datamunge_realloc(seg, 3 * nc * sizeof *seg);
        if (!grown) {
          st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_tail_index: out of memory");
          goto done;
        }
        seg = grown, cap = nc;
      }
      seg[3 * ns] = x, seg[3 * ns + 1] = kmax < x + step ? kmax : x + step, seg[3 * ns + 2] = reference;
      ++ns;
    }
    {
      /* De-interleave into x0, x1, y (the buffer holds 3 * cap values). */
      double *x0, *x1, *y;
      double* cols = (double*)datamunge_alloc((ns ? 3 * ns : 1) * sizeof *cols);
      if (!cols) {
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_tail_index: out of memory");
        goto done;
      }
      x0 = cols, x1 = x0 + ns, y = x1 + ns;
      for (i = 0; i < ns; ++i) x0[i] = seg[3 * i], x1[i] = seg[3 * i + 1], y[i] = seg[3 * i + 2];
      st = datamunge_plot_segments(p, x0, ns, y, ns, x1, ns, y, ns, ink, 1.4);
      datamunge_free(cols);
      if (st != DATAMUNGE_OK) goto done;
    }
  }
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Extreme value index against k")));
  if (isfinite(reference))
    datamunge_text_snprintf(sub, sizeof sub,
                            "%zu observations; %g%% pointwise bands (ignore bias); dashed: \xce\xbe = %.3g", n,
                            100 * confidence, reference);
  else
    datamunge_text_snprintf(sub, sizeof sub, "%zu observations; %g%% pointwise bands (ignore bias)", n,
                            100 * confidence);
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(sub)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("k (number of upper order statistics)")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Estimated \xce\xbe")));
  CHECK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), (double)k_min, (double)k_max));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), ylo, yhi));
#undef CHECK
done:
  for (m = 0; m < n_methods; ++m) datamunge_free(paths[m].k);
  datamunge_free(paths);
  datamunge_free(seg);
  return st;
}
