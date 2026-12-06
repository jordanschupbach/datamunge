/** @file ode_plots.c
 *  @brief ODE figures: solutions, phase portraits, step histories, work-precision, convergence
 *         and stability regions.
 */
#include <datamunge/ode/ode_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/log_axis.h>
#include <datamunge/plot/palette.h>

#include "../base/platform/complex.h"
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>

#define FV DATAMUNGE_PLOT_FORMAT_VALUE_SIZE

static datamunge_status op_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "ODE plots: out of memory"); }

static void* op_alloc(size_t n, size_t size) {
  if (n == 0) n = 1;
  if (n > SIZE_MAX / size) return NULL;
  return datamunge_alloc(n * size);
}

/** @brief "%.2e" for very small or large magnitudes, else format_value(v, 3). */
static void op_compact(double v, char* buf) {
  const double a = fabs(v);
  if (a != 0 && (a < 1e-3 || a >= 1e6))
    datamunge_text_snprintf(buf, FV, "%.2e", v);
  else
    datamunge_plot_format_value(v, 3, buf, FV);
}

/** @brief Formats into a fresh string (numbers as in the C locale); NULL when out of memory. */
static char* op_format(const char* format, ...) {
  datamunge_text_buffer b = {0};
  char* s = NULL;
  va_list args;
  va_start(args, format);
  datamunge_text_vappendf(&b, format, args);
  va_end(args);
  if (datamunge_text_take(&b, &s) != DATAMUNGE_OK) return NULL;
  return s;
}

/** @brief Sets a text from a fresh string and frees it. */
static datamunge_status op_set(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, char* s) {
  datamunge_status st;
  if (!s) return op_oom();
  st = datamunge_plot_set_text(p, which, datamunge_text_of(s));
  datamunge_free(s);
  return st;
}

static datamunge_status op_set_text(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, const char* s) {
  return datamunge_plot_set_text(p, which, datamunge_text_of(s));
}

/** @brief Line layer with a fresh label string (freed). */
static datamunge_status op_line_owned(datamunge_plot_PlotBuilder* p, const double* x, const double* y, size_t n,
                                      char* label, datamunge_plot_RGB color, double width) {
  datamunge_status st;
  if (!label) return op_oom();
  st = datamunge_plot_line(p, x, n, y, n, datamunge_text_of(label), color, width);
  datamunge_free(label);
  return st;
}

static datamunge_status op_line(datamunge_plot_PlotBuilder* p, const double* x, const double* y, size_t n,
                                datamunge_text label, datamunge_plot_RGB color, double width) {
  return datamunge_plot_line(p, x, n, y, n, label, color, width);
}

static datamunge_status op_points(datamunge_plot_PlotBuilder* p, const double* x, const double* y, size_t n,
                                  const char* label, datamunge_plot_RGB color, double size) {
  return datamunge_plot_points(p, x, n, y, n, datamunge_text_of(label), color, size);
}

static datamunge_status op_limits(datamunge_plot_PlotBuilder* p, int x, double lo, double hi) {
  datamunge_plot_PlotSettings* s = datamunge_plot_settings(p);
  return x ? datamunge_plot_PlotSettings_set_x_limits(s, lo, hi) : datamunge_plot_PlotSettings_set_y_limits(s, lo, hi);
}

static datamunge_plot_RGB op_rgb(int r, int g, int b, double a) {
  datamunge_plot_RGB c;
  c.r = r, c.g = g, c.b = b, c.alpha = a;
  return c;
}

/** @brief Decade ticks on one axis for log10 data in [lo, hi], thinned to about eight. */
static datamunge_status op_log_axis(datamunge_plot_PlotBuilder* p, int x, double lo, double hi) {
  datamunge_plot_AxisTicks t = {NULL, NULL, 0};
  double* pos = NULL;
  datamunge_text* labels = NULL;
  size_t step, i, k = 0;
  const double top = hi < lo + 1e-9 ? lo + 1e-9 : hi;
  datamunge_status st;
  DATAMUNGE_TRY(datamunge_plot_log10_ticks(pow(10.0, lo), pow(10.0, top), &t));
  pos = (double*)op_alloc(t.n, sizeof *pos);
  labels = (datamunge_text*)op_alloc(t.n, sizeof *labels);
  if (!pos || !labels) {
    st = op_oom();
    goto done;
  }
  step = (t.n + 7) / 8;
  for (i = 0; i < t.n; ++i)
    if (step <= 1 || fabs(fmod(round(t.positions[i]), (double)step)) < 0.5)
      pos[k] = t.positions[i], labels[k] = datamunge_text_of(t.labels[i]), ++k;
  if (k < 2) {
    for (i = 0; i < t.n; ++i) pos[i] = t.positions[i], labels[i] = datamunge_text_of(t.labels[i]);
    k = t.n;
  }
  st = x ? datamunge_plot_x_ticks(p, pos, k, labels, k) : datamunge_plot_y_ticks(p, pos, k, labels, k);
done:
  datamunge_free(pos);
  datamunge_free(labels);
  datamunge_plot_AxisTicks_free(&t);
  return st;
}

static double op_cat(const datamunge_cvec_f64* v, size_t i) { return v->data[(ptrdiff_t)i * v->stride]; }

/* ------------------------------------------------------------------ solution */

/** @brief Writes component @p i's name ("y<i>" without names) into a fresh string. */
static char* op_name(const datamunge_text* names, size_t n_names, size_t i) {
  if (n_names) return op_format("%.*s", (int)names[i].size, names[i].data ? names[i].data : "");
  return op_format("y%zu", i);
}

datamunge_status datamunge_ode_plot_ode_solution(datamunge_plot_PlotBuilder* p, const double* t, size_t n,
                                                const datamunge_cvec_f64* y, size_t n_y, const datamunge_text* names,
                                                size_t n_names, datamunge_ode_ExactSolution exact, void* user,
                                                datamunge_text title) {
  static const datamunge_plot_RGB grey = {148, 163, 184, 1.0};
  size_t d, k, i, worst_i = 0;
  double lo = INFINITY, hi = -INFINITY, worst = -1, worst_t = 0;
  double *ex = NULL, *v = NULL;
  char a[FV], b[FV];
  datamunge_status st = DATAMUNGE_OK;
  if (n < 2 || n_y != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_ode_solution: need at least two samples");
  d = y[0].size;
  for (k = 0; k < n; ++k)
    if (y[k].size != d || d == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_ode_solution: ragged states");
  if (n_names != 0 && n_names != d)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_ode_solution: one name per component");
  if (d > SIZE_MAX / sizeof(double) / n) return op_oom();
  v = (double*)op_alloc(n, sizeof *v);
  if (!v) return op_oom();
  if (exact) {
    ex = (double*)op_alloc(d * n, sizeof *ex);
    if (!ex) {
      st = op_oom();
      goto done;
    }
    for (k = 0; k < n; ++k) {
      const double* e = NULL;
      size_t ne = 0;
      if ((st = exact(user, t[k], &e, &ne)) != DATAMUNGE_OK) goto done;
      if (ne != d) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_ode_solution: exact solution has the wrong dimension");
        goto done;
      }
      for (i = 0; i < d; ++i) {
        const double err = fabs(e[i] - op_cat(&y[k], i));
        ex[i * n + k] = e[i];
        if (err > worst) worst = err, worst_t = t[k], worst_i = i;
      }
    }
  }
  for (i = 0; i < d; ++i) {
    for (k = 0; k < n; ++k) {
      v[k] = op_cat(&y[k], i);
      lo = v[k] < lo ? v[k] : lo;
      hi = hi < v[k] ? v[k] : hi;
    }
    if (exact && (st = op_line(p, t, ex + i * n, n, datamunge_text_of(""), grey, 4.0)) != DATAMUNGE_OK) goto done;
    if ((st = op_line_owned(p, t, v, n, op_name(names, n_names, i), datamunge_plot_class_color(i), 1.8)) != DATAMUNGE_OK)
      goto done;
  }
  if (exact && (st = op_line(p, t, ex, 1, datamunge_text_of("exact"), grey, 4.0)) != DATAMUNGE_OK) goto done;
  if ((st = op_limits(p, 0, lo - 0.05 * (hi - lo + 1e-12), hi + 0.3 * (hi - lo + 1e-12))) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title)) != DATAMUNGE_OK) goto done;
  if ((st = op_set_text(p, DATAMUNGE_PLOT_X_LABEL, "t")) != DATAMUNGE_OK) goto done;
  if ((st = op_set_text(p, DATAMUNGE_PLOT_Y_LABEL, "state")) != DATAMUNGE_OK) goto done;
  if (exact) {
    char* nm = op_name(names, n_names, worst_i);
    if (!nm) {
      st = op_oom();
      goto done;
    }
    op_compact(worst, a);
    op_compact(worst_t, b);
    st = op_set(p, DATAMUNGE_PLOT_SUBTITLE, op_format("%zu samples; largest error %s (%s at t = %s)", n, a, nm, b));
    datamunge_free(nm);
  } else {
    st = op_set(p, DATAMUNGE_PLOT_SUBTITLE, op_format("%zu samples", n));
  }
  if (st == DATAMUNGE_OK) datamunge_plot_PlotSettings_set_size(datamunge_plot_settings(p), 900, 480);
done:
  datamunge_free(ex);
  datamunge_free(v);
  return st;
}

/* ------------------------------------------------------------------ phase portrait */

datamunge_ode_PhasePortraitOptions datamunge_ode_PhasePortraitOptions_default(void) {
  datamunge_ode_PhasePortraitOptions o;
  o.x_range[0] = -3, o.x_range[1] = 3;
  o.y_range[0] = -3, o.y_range[1] = 3;
  o.arrows = 17;
  o.nullclines = true;
  o.trajectories = NULL;
  o.trajectory_sizes = NULL;
  o.n_trajectories = 0;
  o.names[0] = datamunge_text_of("x");
  o.names[1] = datamunge_text_of("y");
  o.time = 0;
  o.title = datamunge_text_of("Phase portrait");
  return o;
}

static datamunge_status op_field(const datamunge_ode_RHS* rhs, double time, double x, double y, double out[2]) {
  const double state[2] = {x, y};
  const double* v = NULL;
  size_t n = 0;
  DATAMUNGE_TRY(rhs->evaluate(rhs->self, time, state, 2, &v, &n));
  if (n != 2 || !isfinite(v[0]) || !isfinite(v[1]))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_phase_portrait: the field must be two-dimensional and finite");
  out[0] = v[0], out[1] = v[1];
  return DATAMUNGE_OK;
}

/** @brief Whether z changes sign over cell (j, i) of a G x G grid stored row by row. */
static bool op_changes(const double* z, size_t G, size_t j, size_t i) {
  const double a = z[j * G + i], b = z[j * G + i + 1], c = z[(j + 1) * G + i], e = z[(j + 1) * G + i + 1];
  double mn = a, mx = a;
  mn = b < mn ? b : mn, mn = c < mn ? c : mn, mn = e < mn ? e : mn;
  mx = mx < b ? b : mx, mx = mx < c ? c : mx, mx = mx < e ? e : mx;
  return mn <= 0 && mx >= 0 && mx > mn;
}

/** @brief Number of 8-connected groups of set cells in an m x m mask (cleared on return). */
static size_t op_components(char* both, size_t m, size_t* stack) {
  size_t count = 0, j, i;
  for (j = 0; j < m; ++j)
    for (i = 0; i < m; ++i) {
      size_t top = 0;
      if (!both[j * m + i]) continue;
      ++count;
      both[j * m + i] = 0;
      stack[top++] = j * m + i;
      while (top > 0) {
        const size_t cell = stack[--top], a = cell / m, b = cell % m;
        int da, db;
        for (da = -1; da <= 1; ++da)
          for (db = -1; db <= 1; ++db) {
            const ptrdiff_t na = (ptrdiff_t)a + da, nb = (ptrdiff_t)b + db;
            if (na < 0 || nb < 0 || na >= (ptrdiff_t)m || nb >= (ptrdiff_t)m || !both[(size_t)na * m + (size_t)nb])
              continue;
            both[(size_t)na * m + (size_t)nb] = 0;
            stack[top++] = (size_t)na * m + (size_t)nb;
          }
      }
    }
  return count;
}

static double op_clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

datamunge_status datamunge_ode_plot_phase_portrait(datamunge_plot_PlotBuilder* p, const datamunge_ode_RHS* rhs,
                                                  const datamunge_ode_PhasePortraitOptions* o) {
  enum { G = 121 };
  static const datamunge_plot_RGB c0 = {217, 119, 6, 1.0}, c1 = {124, 58, 237, 1.0};
  const double X0 = o->x_range[0], X1 = o->x_range[1], Y0 = o->y_range[0], Y1 = o->y_range[1];
  double gx[G], gy[G];
  double *f0 = NULL, *f1 = NULL, *arrows = NULL, *tx = NULL, *ty = NULL;
  char* both = NULL;
  size_t* stack = NULL;
  datamunge_cvec_f64 rows0[G], rows1[G];
  size_t i, j, k, A, crossings, longest = 2;
  double cell, smin = INFINITY, smax = 0;
  char a[FV], b[FV];
  datamunge_status st = DATAMUNGE_OK;
  if (!(X1 > X0) || !(Y1 > Y0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_phase_portrait: window must be increasing");
  if (o->arrows < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_phase_portrait: need at least 2 arrows per side");
  A = o->arrows;
  if (A > SIZE_MAX / A / 5 / sizeof(double)) return op_oom();
  for (k = 0; k < o->n_trajectories; ++k)
    if (o->trajectory_sizes[k] > longest) longest = o->trajectory_sizes[k];
  f0 = (double*)op_alloc(G * G, sizeof *f0);
  f1 = (double*)op_alloc(G * G, sizeof *f1);
  both = (char*)op_alloc((G - 1) * (G - 1), 1);
  stack = (size_t*)op_alloc((G - 1) * (G - 1), sizeof *stack);
  arrows = (double*)op_alloc(A * A * 5, sizeof *arrows);
  tx = (double*)op_alloc(longest, sizeof *tx);
  ty = (double*)op_alloc(longest, sizeof *ty);
  if (!f0 || !f1 || !both || !stack || !arrows || !tx || !ty) {
    st = op_oom();
    goto done;
  }
  /* Nullclines on a fine grid; contour() takes z[y][x]. */
  for (i = 0; i < G; ++i)
    gx[i] = X0 + (X1 - X0) * (double)i / (double)(G - 1), gy[i] = Y0 + (Y1 - Y0) * (double)i / (double)(G - 1);
  for (j = 0; j < G; ++j)
    for (i = 0; i < G; ++i) {
      double v[2] = {0};
      if ((st = op_field(rhs, o->time, gx[i], gy[j], v)) != DATAMUNGE_OK) goto done;
      f0[j * G + i] = v[0], f1[j * G + i] = v[1];
    }
  /* Cells where both components change sign; touching cells count as one candidate equilibrium. */
  for (j = 0; j + 1 < G; ++j)
    for (i = 0; i + 1 < G; ++i) both[j * (G - 1) + i] = (char)(op_changes(f0, G, j, i) && op_changes(f1, G, j, i));
  crossings = op_components(both, G - 1, stack);
  if (o->nullclines) {
    char* l0 = op_format("%.*s' = 0", (int)o->names[0].size, o->names[0].data ? o->names[0].data : "");
    char* l1 = op_format("%.*s' = 0", (int)o->names[1].size, o->names[1].data ? o->names[1].data : "");
    for (j = 0; j < G; ++j) rows0[j] = datamunge_cvec_f64_of(f0 + j * G, G), rows1[j] = datamunge_cvec_f64_of(f1 + j * G, G);
    if (!l0 || !l1) st = op_oom();
    if (st == DATAMUNGE_OK) st = datamunge_plot_contour(p, gx, G, gy, G, rows0, G, 0.0, c0, 2.0);
    if (st == DATAMUNGE_OK) st = datamunge_plot_contour(p, gx, G, gy, G, rows1, G, 0.0, c1, 2.0);
    if (st == DATAMUNGE_OK) st = op_line(p, gx, gy, 1, datamunge_text_of(l0), c0, 2.0);
    if (st == DATAMUNGE_OK) st = op_line(p, gx, gy, 1, datamunge_text_of(l1), c1, 2.0);
    datamunge_free(l0);
    datamunge_free(l1);
    if (st != DATAMUNGE_OK) goto done;
  }
  /* Arrows of equal length; shade by speed (darker is faster). */
  {
    const double wx = X1 - X0, wy = Y1 - Y0;
    cell = (wy < wx ? wy : wx) / (double)A;
  }
  for (j = 0; j < A; ++j)
    for (i = 0; i < A; ++i) {
      const double x = X0 + (X1 - X0) * ((double)i + 0.5) / (double)A;
      const double y = Y0 + (Y1 - Y0) * ((double)j + 0.5) / (double)A;
      double v[2] = {0}, sp;
      double* r = arrows + 5 * (j * A + i);
      if ((st = op_field(rhs, o->time, x, y, v)) != DATAMUNGE_OK) goto done;
      sp = hypot(v[0], v[1]);
      smin = sp < smin ? sp : smin;
      smax = smax < sp ? sp : smax;
      r[0] = x, r[1] = y, r[2] = v[0], r[3] = v[1], r[4] = sp;
    }
  /* Grid speeds include the arrow grid only; also check the fine grid for the range. */
  for (j = 0; j < G; ++j)
    for (i = 0; i < G; ++i) {
      const double sp = hypot(f0[j * G + i], f1[j * G + i]);
      smin = sp < smin ? sp : smin;
      smax = smax < sp ? sp : smax;
    }
  for (k = 0; k < A * A; ++k) {
    const double* r = arrows + 5 * k;
    double t, shade, L, ax, ay, adx, ady;
    datamunge_plot_RGB c;
    if (r[4] == 0) continue;
    t = smax > smin ? (r[4] - smin) / (smax - smin) : 1;
    shade = 0.35 + 0.65 * t;
    c = op_rgb((uint8_t)(203 - 133 * shade), (uint8_t)(213 - 128 * shade), (uint8_t)(225 - 120 * shade), 1.0);
    L = 0.75 * cell / r[4];
    ax = r[0] - 0.5 * r[2] * L, ay = r[1] - 0.5 * r[3] * L, adx = r[2] * L, ady = r[3] * L;
    if ((st = datamunge_plot_arrows(p, &ax, 1, &ay, 1, &adx, 1, &ady, 1, 0.3, c, 1.3)) != DATAMUNGE_OK) goto done;
  }
  for (k = 0; k < o->n_trajectories; ++k) {
    const datamunge_cvec_f64* tr = o->trajectories[k];
    const size_t n = o->trajectory_sizes[k];
    if (n < 2 || tr[0].size < 2) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "plot_phase_portrait: trajectories need at least two two-dimensional states");
      goto done;
    }
    for (i = 1; i < n; ++i)
      if (tr[i].size < 2) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "plot_phase_portrait: trajectories need at least two two-dimensional states");
        goto done;
      }
    for (i = 0; i < n; ++i) tx[i] = op_clamp(op_cat(&tr[i], 0), X0, X1), ty[i] = op_clamp(op_cat(&tr[i], 1), Y0, Y1);
    if ((st = op_line(p, tx, ty, n, datamunge_text_of(k == 0 ? "trajectories" : ""), datamunge_plot_class_color(0),
                      2.0)) != DATAMUNGE_OK)
      goto done;
    if ((st = op_points(p, tx, ty, 1, "", datamunge_plot_class_color(0), 4.0)) != DATAMUNGE_OK) goto done;
  }
  if ((st = op_limits(p, 1, X0, X1)) != DATAMUNGE_OK) goto done;
  if ((st = op_limits(p, 0, Y0, Y1 + 0.25 * (Y1 - Y0))) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, o->title)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, o->names[0])) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, o->names[1])) != DATAMUNGE_OK) goto done;
  op_compact(smin, a);
  op_compact(smax, b);
  if ((st = op_set(p, DATAMUNGE_PLOT_SUBTITLE, op_format("speed %s to %s; nullclines cross in %zu place%s", a, b,
                                                         crossings, crossings == 1 ? "" : "s"))) != DATAMUNGE_OK)
    goto done;
  datamunge_plot_PlotSettings_set_size(datamunge_plot_settings(p), 720, 680);
done:
  datamunge_free(f0);
  datamunge_free(f1);
  datamunge_free(both);
  datamunge_free(stack);
  datamunge_free(arrows);
  datamunge_free(tx);
  datamunge_free(ty);
  return st;
}

/* ------------------------------------------------------------------ step history */

datamunge_status datamunge_ode_plot_step_history(datamunge_plot_PlotBuilder* steps, datamunge_plot_PlotBuilder* errors,
                                                const datamunge_ode_ODEAttempt* attempts, size_t n, double start,
                                                double end, size_t function_evaluations, bool* any_error) {
  static const datamunge_plot_RGB red = {220, 38, 38, 1.0};
  double *buf, *ax, *ay, *rx, *ry, *ex, *ey;
  size_t na = 0, nr = 0, ne = 0, k;
  double lo = INFINITY, hi = -INFINITY;
  char a[FV], b[FV];
  bool err = false;
  datamunge_status st = DATAMUNGE_OK;
  *any_error = false;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_step_history: the trace has no attempts");
  if (n > SIZE_MAX / 6) return op_oom();
  buf = (double*)op_alloc(6 * n, sizeof *buf);
  if (!buf) return op_oom();
  ax = buf, ay = ax + n, rx = ay + n, ry = rx + n, ex = ry + n, ey = ex + n;
  for (k = 0; k < n; ++k) {
    const datamunge_ode_ODEAttempt* at = &attempts[k];
    const double ls = log10(at->step);
    if (at->accepted)
      ax[na] = at->time_before, ay[na++] = ls;
    else
      rx[nr] = at->time_before, ry[nr++] = ls;
    lo = ls < lo ? ls : lo;
    hi = hi < ls ? ls : hi;
    if (at->kind == DATAMUNGE_ODE_ATTEMPT_RK45_TRIAL) {
      err = true;
      ex[ne] = at->time_before, ey[ne++] = log10(op_clamp(at->error_norm, 1e-12, 1e12));
    }
  }
  if (na) {
    if ((st = op_line(steps, ax, ay, na, datamunge_text_of(""), datamunge_plot_class_color(0), 1.0)) != DATAMUNGE_OK)
      goto done;
    if ((st = op_points(steps, ax, ay, na, "accepted", datamunge_plot_class_color(2), 3.0)) != DATAMUNGE_OK) goto done;
  }
  if (nr && (st = op_points(steps, rx, ry, nr, "rejected", datamunge_plot_class_color(1), 4.0)) != DATAMUNGE_OK)
    goto done;
  if ((st = op_log_axis(steps, 0, lo, hi)) != DATAMUNGE_OK) goto done;
  if ((st = op_limits(steps, 0, lo - 0.1 * (hi - lo + 1e-9) - 0.05, hi + 0.4 * (hi - lo + 1e-9) + 0.05)) != DATAMUNGE_OK)
    goto done;
  if ((st = op_set_text(steps, DATAMUNGE_PLOT_TITLE, "Step size")) != DATAMUNGE_OK) goto done;
  if ((st = op_set_text(steps, DATAMUNGE_PLOT_X_LABEL, "t at the start of the step")) != DATAMUNGE_OK) goto done;
  if ((st = op_set_text(steps, DATAMUNGE_PLOT_Y_LABEL, "step (log scale)")) != DATAMUNGE_OK) goto done;
  op_compact(pow(10.0, lo), a);
  op_compact(pow(10.0, hi), b);
  if ((st = op_set(steps, DATAMUNGE_PLOT_SUBTITLE,
                   op_format("%zu accepted, %zu rejected; steps %s to %s; %zu callbacks", na, nr, a, b,
                             function_evaluations))) != DATAMUNGE_OK)
    goto done;
  if (err) {
    double elo = ey[0], ehi = ey[0], top, bottom;
    const double sx[2] = {start, end}, sy[2] = {0, 0};
    size_t near = 0;
    for (k = 1; k < ne; ++k) {
      if (ey[k] < elo) elo = ey[k];
      if (!(ey[k] < ehi)) ehi = ey[k];
    }
    top = ehi < 0.0 ? 0.0 : ehi;
    bottom = 0.0 < elo ? 0.0 : elo;
    if ((st = op_line(errors, sx, sy, 2, datamunge_text_of("accept if \xE2\x89\xA4 1"), red, 1.2)) != DATAMUNGE_OK)
      goto done;
    if ((st = op_points(errors, ex, ey, ne, "", datamunge_plot_class_color(0), 3.0)) != DATAMUNGE_OK) goto done;
    if ((st = op_log_axis(errors, 0, bottom, top)) != DATAMUNGE_OK) goto done;
    if ((st = op_limits(errors, 0, bottom - 0.1 * (top - bottom + 1e-9), top + 0.4 * (top - bottom + 1e-9))) !=
        DATAMUNGE_OK)
      goto done;
    if ((st = op_set_text(errors, DATAMUNGE_PLOT_TITLE, "Scaled error estimate")) != DATAMUNGE_OK) goto done;
    if ((st = op_set_text(errors, DATAMUNGE_PLOT_X_LABEL, "t at the start of the step")) != DATAMUNGE_OK) goto done;
    if ((st = op_set_text(errors, DATAMUNGE_PLOT_Y_LABEL, "error norm (log scale)")) != DATAMUNGE_OK) goto done;
    for (k = 0; k < ne; ++k) near += ey[k] > log10(0.1) && ey[k] <= 0;
    if ((st = op_set(errors, DATAMUNGE_PLOT_SUBTITLE, op_format("%zu of %zu trials between 0.1 and 1", near, ne))) !=
        DATAMUNGE_OK)
      goto done;
  }
  *any_error = err;
done:
  datamunge_free(buf);
  return st;
}

/* ------------------------------------------------------------------ work-precision, convergence */

/** @brief Stable merge sort of (x, y) pairs in lexicographic order (std::pair operator<). */
static void op_sort_pairs(double* x, double* y, size_t n, double* tx, double* ty) {
  size_t width, i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      const size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
      size_t a = i, b = mid, k = i;
      while (a < mid && b < end) {
        const bool take_b = x[b] < x[a] || (!(x[a] < x[b]) && y[b] < y[a]);
        if (take_b)
          tx[k] = x[b], ty[k++] = y[b], ++b;
        else
          tx[k] = x[a], ty[k++] = y[a], ++a;
      }
      while (a < mid) tx[k] = x[a], ty[k++] = y[a], ++a;
      while (b < end) tx[k] = x[b], ty[k++] = y[b], ++b;
    }
    memcpy(x, tx, n * sizeof *x);
    memcpy(y, ty, n * sizeof *y);
  }
}

/** @brief Grows a scratch buffer of 4 n doubles. */
static datamunge_status op_reserve(double** buf, size_t* cap, size_t n) {
  double* next;
  if (n <= *cap) return DATAMUNGE_OK;
  if (n > SIZE_MAX / 4 / sizeof(double)) return op_oom();
  next = (double*)datamunge_realloc(*buf, 4 * n * sizeof *next);
  if (!next) return op_oom();
  *buf = next, *cap = n;
  return DATAMUNGE_OK;
}

static datamunge_status op_log_frame(datamunge_plot_PlotBuilder* p, double xlo, double xhi, double ylo, double yhi) {
  DATAMUNGE_TRY(op_log_axis(p, 1, xlo, xhi));
  DATAMUNGE_TRY(op_log_axis(p, 0, ylo, yhi));
  DATAMUNGE_TRY(op_limits(p, 1, xlo - 0.05 * (xhi - xlo + 1e-9), xhi + 0.05 * (xhi - xlo + 1e-9)));
  return op_limits(p, 0, ylo - 0.05 * (yhi - ylo + 1e-9), yhi + 0.35 * (yhi - ylo + 1e-9));
}

static datamunge_status op_finish(datamunge_plot_PlotBuilder* p, datamunge_text title, datamunge_text_buffer* sub,
                                  const char* xl, const char* yl, size_t w, size_t h) {
  char* s = NULL;
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title));
  DATAMUNGE_TRY(datamunge_text_take(sub, &s));
  DATAMUNGE_TRY(op_set(p, DATAMUNGE_PLOT_SUBTITLE, s));
  DATAMUNGE_TRY(op_set_text(p, DATAMUNGE_PLOT_X_LABEL, xl));
  DATAMUNGE_TRY(op_set_text(p, DATAMUNGE_PLOT_Y_LABEL, yl));
  datamunge_plot_PlotSettings_set_size(datamunge_plot_settings(p), w, h);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_ode_plot_work_precision(datamunge_plot_PlotBuilder* p,
                                                  const datamunge_ode_WorkPrecisionSeries* series, size_t n,
                                                  datamunge_text title) {
  double xlo = INFINITY, xhi = -INFINITY, ylo = INFINITY, yhi = -INFINITY;
  datamunge_text_buffer sub = {0};
  double* buf = NULL;
  size_t cap = 0, k, i;
  char c[FV];
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_work_precision: no series");
  datamunge_text_appendf(&sub, "work to reach 1e-6: ");
  for (k = 0; k < n; ++k) {
    const datamunge_ode_WorkPrecisionSeries* s = &series[k];
    const size_t m = s->n_work;
    double reach = INFINITY, *x, *y;
    if (m == 0 || m != s->n_error) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_work_precision: work and error must match");
      goto done;
    }
    if ((st = op_reserve(&buf, &cap, m)) != DATAMUNGE_OK) goto done;
    x = buf, y = buf + m;
    for (i = 0; i < m; ++i) {
      if (!(s->work[i] > 0) || !(s->error[i] > 0)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_work_precision: values must be positive");
        goto done;
      }
      x[i] = log10(s->work[i]), y[i] = log10(s->error[i]);
      if (s->error[i] < 1e-6) reach = s->work[i] < reach ? s->work[i] : reach;
    }
    op_sort_pairs(x, y, m, buf + 2 * m, buf + 3 * m);
    for (i = 0; i < m; ++i) {
      xlo = x[i] < xlo ? x[i] : xlo, xhi = xhi < x[i] ? x[i] : xhi;
      ylo = y[i] < ylo ? y[i] : ylo, yhi = yhi < y[i] ? y[i] : yhi;
    }
    if ((st = op_line(p, x, y, m, s->name, datamunge_plot_class_color(k), 2.0)) != DATAMUNGE_OK) goto done;
    if ((st = op_points(p, x, y, m, "", datamunge_plot_class_color(k), 4.0)) != DATAMUNGE_OK) goto done;
    if (isfinite(reach))
      op_compact(reach, c);
    else
      strcpy(c, "never");
    datamunge_text_appendf(&sub, "%s%.*s %s", k ? ", " : "", (int)s->name.size, s->name.data ? s->name.data : "", c);
  }
  if ((st = op_log_frame(p, xlo, xhi, ylo, yhi)) != DATAMUNGE_OK) goto done;
  st = op_finish(p, title, &sub, "work (log scale)", "error (log scale)", 820, 540);
done:
  datamunge_text_buffer_free(&sub);
  datamunge_free(buf);
  return st;
}

datamunge_status datamunge_ode_observed_order(const double* h, size_t n_h, const double* e, size_t n_e, double* out) {
  double mx = 0, my = 0, sxx = 0, sxy = 0;
  size_t i;
  if (n_h < 2 || n_h != n_e)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "observed_order: need at least two matching points");
  for (i = 0; i < n_h; ++i) {
    if (!(h[i] > 0) || !(e[i] > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "observed_order: values must be positive");
    mx += log(h[i]) / (double)n_h, my += log(e[i]) / (double)n_h;
  }
  for (i = 0; i < n_h; ++i) {
    const double dx = log(h[i]) - mx;
    sxx += dx * dx, sxy += dx * (log(e[i]) - my);
  }
  if (!(sxx > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "observed_order: step sizes must differ");
  *out = sxy / sxx;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_ode_plot_convergence_order(datamunge_plot_PlotBuilder* p,
                                                     const datamunge_ode_ConvergenceSeries* series, size_t n,
                                                     datamunge_text title) {
  double xlo = INFINITY, xhi = -INFINITY, ylo = INFINITY, yhi = -INFINITY;
  datamunge_text_buffer sub = {0};
  double* buf = NULL;
  size_t cap = 0, k, i;
  char qs[FV], es[FV];
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_convergence_order: no series");
  datamunge_text_appendf(&sub, "fitted (expected) order: ");
  for (k = 0; k < n; ++k) {
    const datamunge_ode_ConvergenceSeries* s = &series[k];
    const size_t m = s->n_step;
    const datamunge_plot_RGB c = datamunge_plot_class_color(k);
    double q = 0, *x, *y;
    if ((st = datamunge_ode_observed_order(s->step, s->n_step, s->error, s->n_error, &q)) != DATAMUNGE_OK) goto done;
    if ((st = op_reserve(&buf, &cap, m)) != DATAMUNGE_OK) goto done;
    x = buf, y = buf + m;
    for (i = 0; i < m; ++i) x[i] = log10(s->step[i]), y[i] = log10(s->error[i]);
    op_sort_pairs(x, y, m, buf + 2 * m, buf + 3 * m);
    for (i = 0; i < m; ++i) {
      xlo = x[i] < xlo ? x[i] : xlo, xhi = xhi < x[i] ? x[i] : xhi;
      ylo = y[i] < ylo ? y[i] : ylo, yhi = yhi < y[i] ? y[i] : yhi;
    }
    datamunge_plot_format_value(q, 2, qs, sizeof qs);
    if ((st = op_line_owned(p, x, y, m,
                            op_format("%.*s (order %s)", (int)s->name.size, s->name.data ? s->name.data : "", qs), c,
                            2.0)) != DATAMUNGE_OK)
      goto done;
    if ((st = op_points(p, x, y, m, "", c, 4.0)) != DATAMUNGE_OK) goto done;
    if (s->expected_order > 0) {
      /* Reference slope through the finest point, offset down by half a decade. */
      const double x0 = x[0], y0 = y[0] - 0.5;
      const double rx[2] = {x0, x[m - 1]}, ry[2] = {y0, y0 + s->expected_order * (x[m - 1] - x0)};
      if ((st = op_line(p, rx, ry, 2, datamunge_text_of(""), op_rgb(c.r, c.g, c.b, 0.45), 1.2)) != DATAMUNGE_OK)
        goto done;
      ylo = y0 < ylo ? y0 : ylo;
    }
    datamunge_text_appendf(&sub, "%s%.*s %s", k ? ", " : "", (int)s->name.size, s->name.data ? s->name.data : "", qs);
    if (s->expected_order > 0) {
      datamunge_plot_format_value(s->expected_order, 2, es, sizeof es);
      datamunge_text_appendf(&sub, " (%s)", es);
    }
  }
  if ((st = op_log_frame(p, xlo, xhi, ylo, yhi)) != DATAMUNGE_OK) goto done;
  st = op_finish(p, title, &sub, "step size h (log scale)", "error (log scale)", 900, 560);
done:
  datamunge_text_buffer_free(&sub);
  datamunge_free(buf);
  return st;
}

/* ------------------------------------------------------------------ stability */

datamunge_status datamunge_ode_stability_function(int method, double re, double im, double* out_re, double* out_im) {
  const datamunge_complex z = datamunge_complex_make(re, im);
  datamunge_complex r;
  switch (method) {
    case DATAMUNGE_ODE_EULER:
      r = datamunge_complex_add_real(1.0, z);
      break;
    case DATAMUNGE_ODE_MIDPOINT:
    case DATAMUNGE_ODE_RK4:
    case DATAMUNGE_ODE_RK45: {
      const datamunge_complex z2 = datamunge_complex_mul(z, z);
      r = datamunge_complex_add(datamunge_complex_add_real(1.0, z), datamunge_complex_div_real(z2, 2.0));
      if (method != DATAMUNGE_ODE_MIDPOINT) {
        const datamunge_complex z3 = datamunge_complex_mul(z2, z);
        const datamunge_complex z4 = datamunge_complex_mul(z3, z);
        r = datamunge_complex_add(r, datamunge_complex_div_real(z3, 6.0));
        r = datamunge_complex_add(r, datamunge_complex_div_real(z4, 24.0));
        if (method == DATAMUNGE_ODE_RK45) {
          const datamunge_complex z5 = datamunge_complex_mul(z4, z);
          const datamunge_complex z6 = datamunge_complex_mul(z5, z);
          r = datamunge_complex_add(r, datamunge_complex_div_real(z5, 120.0));
          r = datamunge_complex_add(r, datamunge_complex_div_real(z6, 600.0));
        }
      }
      break;
    }
    default:
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "stability_function: only one-step methods have a stability function here");
  }
  *out_re = datamunge_complex_re(r), *out_im = datamunge_complex_im(r);
  return DATAMUNGE_OK;
}

static datamunge_status op_abs(const datamunge_ode_StabilityFunction* f, double re, double im, double* out) {
  double r = 0, i = 0;
  DATAMUNGE_TRY(f->R(f->user, re, im, &r, &i));
  *out = hypot(r, i);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_ode_plot_stability_regions(datamunge_plot_PlotBuilder* p,
                                                     const datamunge_ode_StabilityFunction* methods, size_t n,
                                                     const double rr[2], const double ir[2], size_t grid,
                                                     datamunge_text title) {
  static const datamunge_plot_RGB axis = {100, 116, 139, 1.0};
  static const datamunge_plot_RGB shade[2] = {{255, 255, 255, 0}, {219, 234, 254, 1.0}};
  double *xs = NULL, *ys = NULL, *z = NULL, *in = NULL;
  datamunge_cvec_f64* rows = NULL;
  datamunge_text_buffer sub = {0};
  size_t i, j, k;
  char c[FV];
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_stability_regions: no methods");
  if (!(rr[1] > rr[0]) || !(ir[1] > ir[0]))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_stability_regions: window must be increasing");
  if (grid < 20) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_stability_regions: need at least 20 samples per side");
  if (grid > SIZE_MAX / sizeof(double) / grid) return op_oom();
  xs = (double*)op_alloc(grid, sizeof *xs);
  ys = (double*)op_alloc(grid, sizeof *ys);
  z = (double*)op_alloc(grid * grid, sizeof *z);
  in = (double*)op_alloc(grid * grid, sizeof *in);
  rows = (datamunge_cvec_f64*)op_alloc(grid, sizeof *rows);
  if (!xs || !ys || !z || !in || !rows) {
    st = op_oom();
    goto done;
  }
  for (i = 0; i < grid; ++i)
    xs[i] = rr[0] + (rr[1] - rr[0]) * (double)i / (double)(grid - 1),
    ys[i] = ir[0] + (ir[1] - ir[0]) * (double)i / (double)(grid - 1);
  datamunge_text_appendf(&sub, "stable on [\xE2\x88\x92" "a, 0] up to a = ");
  for (k = 0; k < n; ++k) {
    const datamunge_ode_StabilityFunction* f = &methods[k];
    const double dx = 1e-3;
    double a = 0, lo, hi, v;
    int it;
    for (j = 0; j < grid; ++j)
      for (i = 0; i < grid; ++i)
        if ((st = op_abs(f, xs[i], ys[j], &z[j * grid + i])) != DATAMUNGE_OK) goto done;
    if (k == 0) {
      /* Shade the first region: opaque cells (image takes z[x][y]). */
      for (i = 0; i < grid; ++i)
        for (j = 0; j < grid; ++j) in[i * grid + j] = z[j * grid + i] <= 1 ? 1 : 0;
      for (i = 0; i < grid; ++i) rows[i] = datamunge_cvec_f64_of(in + i * grid, grid);
      if ((st = datamunge_plot_image(p, xs, grid, ys, grid, rows, grid, shade, 2, 0, 1)) != DATAMUNGE_OK) goto done;
    }
    for (j = 0; j < grid; ++j) rows[j] = datamunge_cvec_f64_of(z + j * grid, grid);
    if ((st = datamunge_plot_contour(p, xs, grid, ys, grid, rows, grid, 1.0, datamunge_plot_class_color(k), 2.2)) !=
        DATAMUNGE_OK)
      goto done;
    if ((st = op_line(p, xs, ys, 1, f->name, datamunge_plot_class_color(k), 2.2)) != DATAMUNGE_OK) goto done;
    /* Stability interval on the negative real axis: scan, then refine by bisection. */
    for (;;) {
      if (!(a < 100)) break;
      if ((st = op_abs(f, -(a + dx), 0, &v)) != DATAMUNGE_OK) goto done;
      if (!(v <= 1 + 1e-12)) break;
      a += dx;
    }
    lo = a, hi = a + dx;
    for (it = 0; it < 60; ++it) {
      const double mid = 0.5 * (lo + hi);
      if ((st = op_abs(f, -mid, 0, &v)) != DATAMUNGE_OK) goto done;
      if (v <= 1 + 1e-12)
        lo = mid;
      else
        hi = mid;
    }
    op_compact(lo, c);
    datamunge_text_appendf(&sub, "%s%s %.*s", k ? ", " : "", c, (int)f->name.size, f->name.data ? f->name.data : "");
  }
  {
    const double hx[2] = {rr[0], rr[1]}, zero[2] = {0, 0}, vy[2] = {ir[0], ir[1]};
    if ((st = op_line(p, hx, zero, 2, datamunge_text_of(""), axis, 0.8)) != DATAMUNGE_OK) goto done;
    if ((st = op_line(p, zero, vy, 2, datamunge_text_of(""), axis, 0.8)) != DATAMUNGE_OK) goto done;
  }
  if ((st = op_limits(p, 1, rr[0], rr[1])) != DATAMUNGE_OK) goto done;
  if ((st = op_limits(p, 0, ir[0], ir[1] + 0.3 * (ir[1] - ir[0]))) != DATAMUNGE_OK) goto done;
  st = op_finish(p, title, &sub, "Re(h\xCE\xBB)", "Im(h\xCE\xBB)", 760, 640);
done:
  datamunge_text_buffer_free(&sub);
  datamunge_free(xs);
  datamunge_free(ys);
  datamunge_free(z);
  datamunge_free(in);
  datamunge_free(rows);
  return st;
}
