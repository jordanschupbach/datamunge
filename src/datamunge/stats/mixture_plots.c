/** @file mixture_plots.c
 *  @brief Gaussian mixture ellipses, information-criterion curves and classification uncertainty.
 */
#include <datamunge/stats/mixture_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/class_regions.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief pi (std::numbers::pi). */
#define MIX_PI 3.141592653589793238462643383279502884

/** @brief Segments of the plotted ellipses. */
#define MIX_SEGMENTS 72

/** @brief Ink (17, 24, 39) and the highlight orange (234, 88, 12). */
static const datamunge_plot_RGB mix_ink = {17, 24, 39, 1.0}, mix_orange = {234, 88, 12, 1.0};

/** @brief Out-of-memory error. */
static datamunge_status mix_oom(const char* who) { return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", who); }

/** @brief Element (i, k) of a matrix view. */
static double mix_at(datamunge_cmat_f64 m, size_t i, size_t k) {
  return m.data[(ptrdiff_t)i * m.row_stride + (ptrdiff_t)k * m.col_stride];
}

/** @brief Class palette colour @p k (recycled). */
static datamunge_plot_RGB mix_colour(size_t k) {
  const datamunge_plot_RGB* pal = NULL;
  const size_t n = datamunge_plot_class_palette(&pal);
  return pal[k % n];
}

/** @brief Sets one text of @p p from @p b and empties @p b. */
static datamunge_status mix_set_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which,
                                       datamunge_text_buffer* b, const char* who) {
  datamunge_status st;
  if (b->failed) {
    datamunge_text_buffer_free(b);
    return mix_oom(who);
  }
  st = datamunge_plot_set_text(p, which, datamunge_text_n(b->data, b->size));
  datamunge_text_buffer_free(b);
  return st;
}

/** @brief Appends format_value(v, digits). */
static void mix_append_value(datamunge_text_buffer* b, double v, int digits) {
  char buf[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_plot_format_value(v, digits, buf, sizeof buf);
  datamunge_text_append(b, datamunge_text_of(buf));
}

/** @brief Validates a component, mass and segment count. */
static datamunge_status mix_check_ellipse(const datamunge_stats_GaussianComponent2D* c, double mass, size_t segments) {
  if (!(mass > 0 && mass < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gaussian_ellipse: mass must be in (0, 1)");
  if (segments < 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gaussian_ellipse: at least 3 segments");
  if (!(c->var_x > 0) || !(c->var_x * c->var_y - c->cov_xy * c->cov_xy > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gaussian_ellipse: covariance must be positive definite");
  return DATAMUNGE_OK;
}

/** @brief The segments + 1 ellipse points of a validated component. */
static void mix_ellipse_points(const datamunge_stats_GaussianComponent2D* c, double mass, size_t segments, double* x,
                               double* y) {
  const double r = sqrt(-2 * log(1 - mass));
  const double l11 = sqrt(c->var_x), l21 = c->cov_xy / l11, l22 = sqrt(c->var_y - l21 * l21);
  size_t s;
  for (s = 0; s <= segments; ++s) {
    const double a = 2 * MIX_PI * (double)(s % segments) / (double)segments;
    const double u = r * cos(a), v = r * sin(a);
    x[s] = c->mean_x + l11 * u, y[s] = c->mean_y + l21 * u + l22 * v;
  }
}

datamunge_status datamunge_stats_gaussian_ellipse(const datamunge_stats_GaussianComponent2D* c, double mass,
                                                  size_t segments, double** x, double** y) {
  double *px = NULL, *py = NULL;
  *x = NULL, *y = NULL;
  DATAMUNGE_TRY(mix_check_ellipse(c, mass, segments));
  if (segments >= SIZE_MAX / sizeof(double)) return mix_oom("gaussian_ellipse");
  px = (double*)datamunge_alloc((segments + 1) * sizeof(double));
  py = (double*)datamunge_alloc((segments + 1) * sizeof(double));
  if (!px || !py) {
    datamunge_free(px);
    datamunge_free(py);
    return mix_oom("gaussian_ellipse");
  }
  mix_ellipse_points(c, mass, segments, px, py);
  *x = px, *y = py;
  return DATAMUNGE_OK;
}

/** @brief Most responsible component of each row (first of ties). */
static void mix_map_labels(datamunge_cmat_f64 r, size_t* out) {
  size_t i, k;
  for (i = 0; i < r.rows; ++i) {
    out[i] = 0;
    for (k = 1; k < r.cols; ++k)
      if (mix_at(r, i, k) > mix_at(r, i, out[i])) out[i] = k;
  }
}

datamunge_status datamunge_stats_plot_mixture_components(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                         const double* y, size_t ny,
                                                         const datamunge_stats_GaussianComponent2D* comps,
                                                         size_t ncomps, datamunge_cmat_f64 resp,
                                                         datamunge_text x_label, datamunge_text y_label) {
  static const char who[] = "plot_mixture_components";
  static const double masses[2] = {0.5, 0.95};
  size_t* lab = NULL;
  double *px = NULL, *py, ex[MIX_SEGMENTS + 1], ey[MIX_SEGMENTS + 1];
  datamunge_text_buffer weights = {0}, t = {0};
  size_t k, i, m;
  datamunge_status st = DATAMUNGE_OK;
  if (ncomps == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_mixture_components: no components");
  if (ny != nx || resp.rows != nx || resp.cols != ncomps)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "plot_mixture_components: x, y and responsibilities (rows x components) must match");
  if (nx > SIZE_MAX / sizeof(double) / 2) return mix_oom(who);
  lab = (size_t*)datamunge_alloc((nx ? nx : 1) * sizeof(size_t));
  px = (double*)datamunge_alloc((nx ? 2 * nx : 1) * sizeof(double));
  if (!lab || !px) {
    st = mix_oom(who);
    goto done;
  }
  py = px + nx;
  mix_map_labels(resp, lab);
  for (k = 0; k < ncomps; ++k) {
    const datamunge_plot_RGB col = mix_colour(k);
    for (i = 0, m = 0; i < nx; ++i)
      if (lab[i] == k) px[m] = x[i], py[m] = y[i], ++m;
    if (m) {
      datamunge_text_appendf(&t, "component %zu (w = ", k + 1);
      mix_append_value(&t, comps[k].weight, 3);
      datamunge_text_appendf(&t, ")");
      if (t.failed) {
        st = mix_oom(who);
        goto done;
      }
      st = datamunge_plot_points(p, px, m, py, m, datamunge_text_n(t.data, t.size), datamunge_plot_tint(col, 0.25), 4.0);
      datamunge_text_buffer_free(&t);
      if (st != DATAMUNGE_OK) goto done;
    }
    for (i = 0; i < 2; ++i) {
      if ((st = mix_check_ellipse(&comps[k], masses[i], MIX_SEGMENTS)) != DATAMUNGE_OK) goto done;
      mix_ellipse_points(&comps[k], masses[i], MIX_SEGMENTS, ex, ey);
      if ((st = datamunge_plot_line(p, ex, MIX_SEGMENTS + 1, ey, MIX_SEGMENTS + 1, datamunge_text_of(""), col,
                                    masses[i] == 0.5 ? 2.2 : 1.2)) != DATAMUNGE_OK)
        goto done;
    }
    if ((st = datamunge_plot_points(p, &comps[k].mean_x, 1, &comps[k].mean_y, 1, datamunge_text_of(""), mix_ink, 7.0)) !=
        DATAMUNGE_OK)
      goto done;
    if (weights.size) datamunge_text_appendf(&weights, ", ");
    mix_append_value(&weights, comps[k].weight, 3);
  }
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Mixture components"))) != DATAMUNGE_OK)
    goto done;
  if (weights.failed) {
    st = mix_oom(who);
    goto done;
  }
  datamunge_text_appendf(&t, "%zu component%s; weights ", ncomps, ncomps == 1 ? "" : "s");
  datamunge_text_append(&t, datamunge_text_n(weights.data, weights.size));
  if ((st = mix_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &t, who)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, x_label)) != DATAMUNGE_OK) goto done;
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, y_label);
done:
  datamunge_text_buffer_free(&t);
  datamunge_text_buffer_free(&weights);
  datamunge_free(px);
  datamunge_free(lab);
  return st;
}

/** @brief Whether two texts hold the same bytes. */
static int mix_same(datamunge_text a, datamunge_text b) {
  return a.size == b.size && (a.size == 0 || memcmp(a.data, b.data, a.size) == 0);
}

/** @brief Stable merge sort of @p idx[0, n) by key[idx] with `<` (tmp has room for n). */
static void mix_sort_by(size_t* idx, size_t n, const double* key, size_t* tmp) {
  size_t width, i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      const size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
      size_t a = i, b = mid, o = i;
      while (a < mid && b < end) tmp[o++] = key[idx[b]] < key[idx[a]] ? idx[b++] : idx[a++];
      while (a < mid) tmp[o++] = idx[a++];
      while (b < end) tmp[o++] = idx[b++];
    }
    memcpy(idx, tmp, n * sizeof(size_t));
  }
}

datamunge_status datamunge_stats_plot_information_criterion(datamunge_plot_PlotBuilder* p,
                                                            const datamunge_stats_ModelScore* scores, size_t n,
                                                            datamunge_text criterion, bool lower,
                                                            datamunge_text size_label) {
  static const char who[] = "plot_information_criterion";
  const datamunge_stats_ModelScore *best = NULL, *runner = NULL; /* runner: best model of another family */
  size_t *family_of = NULL, *first_of = NULL, *idx = NULL, *tmp = NULL, *sidx = NULL;
  double *key = NULL, *xs = NULL, *ys = NULL, *sizes = NULL;
  datamunge_text* names = NULL;
  datamunge_text_buffer t = {0}, names_buf = {0};
  size_t nf = 0, i, j, f, m, ns = 0;
  datamunge_status st = DATAMUNGE_OK;
  for (i = 0; i < n; ++i) {
    if (!isfinite(scores[i].score)) continue;
    if (!best || (lower ? scores[i].score < best->score : scores[i].score > best->score)) best = &scores[i];
  }
  if (!best) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_information_criterion: no finite score");
  if (n > SIZE_MAX / sizeof(double) / 4) return mix_oom(who);
  family_of = (size_t*)datamunge_alloc(n * sizeof(size_t));
  first_of = (size_t*)datamunge_alloc(n * sizeof(size_t));
  idx = (size_t*)datamunge_alloc(n * sizeof(size_t));
  tmp = (size_t*)datamunge_alloc(n * sizeof(size_t));
  sidx = (size_t*)datamunge_alloc(n * sizeof(size_t));
  key = (double*)datamunge_alloc(n * sizeof(double));
  xs = (double*)datamunge_alloc(n * sizeof(double));
  ys = (double*)datamunge_alloc(n * sizeof(double));
  sizes = (double*)datamunge_alloc(n * sizeof(double));
  names = (datamunge_text*)datamunge_alloc(n * sizeof(*names));
  if (!family_of || !first_of || !idx || !tmp || !sidx || !key || !xs || !ys || !sizes || !names) {
    st = mix_oom(who);
    goto done;
  }
  /* Families in order of first appearance (finite scores only). */
  for (i = 0; i < n; ++i) {
    key[i] = scores[i].size;
    if (!isfinite(scores[i].score)) continue;
    for (f = 0; f < nf && !mix_same(scores[first_of[f]].family, scores[i].family); ++f) {
    }
    if (f == nf) first_of[nf++] = i;
    family_of[i] = f;
  }
  for (f = 0; f < nf; ++f) {
    const datamunge_plot_RGB col = mix_colour(f);
    for (i = 0, m = 0; i < n; ++i)
      if (isfinite(scores[i].score) && family_of[i] == f) idx[m++] = i;
    mix_sort_by(idx, m, key, tmp);
    for (j = 0; j < m; ++j) {
      const datamunge_stats_ModelScore* s = &scores[idx[j]];
      xs[j] = s->size, ys[j] = s->score;
      if (!mix_same(s->family, best->family) &&
          (!runner || (lower ? s->score < runner->score : s->score > runner->score)))
        runner = s;
    }
    if ((st = datamunge_plot_line(p, xs, m, ys, m, scores[first_of[f]].family, col, 2.2)) != DATAMUNGE_OK) goto done;
    if ((st = datamunge_plot_points(p, xs, m, ys, m, datamunge_text_of(""), col, 5.0)) != DATAMUNGE_OK) goto done;
  }
  if ((st = datamunge_plot_points(p, &best->size, 1, &best->score, 1, datamunge_text_of("best"), mix_orange, 10.0)) !=
      DATAMUNGE_OK)
    goto done;
  for (i = 0; i < n; ++i)
    if (isfinite(scores[i].score)) sidx[ns++] = i;
  mix_sort_by(sidx, ns, key, tmp);
  for (i = 0, m = 0; i < ns; ++i)
    if (m == 0 || !(sizes[m - 1] == key[sidx[i]])) sizes[m++] = key[sidx[i]];
  ns = m;
  {
    bool integral = ns <= 12;
    for (i = 0; i < ns && integral; ++i) integral = sizes[i] == round(sizes[i]);
    if (integral) {
      size_t off = 0;
      for (i = 0; i < ns; ++i) {
        mix_append_value(&names_buf, sizes[i], 6);
        datamunge_text_append(&names_buf, datamunge_text_n("", 1));
      }
      if (names_buf.failed) {
        st = mix_oom(who);
        goto done;
      }
      for (i = 0; i < ns; ++i) {
        names[i] = datamunge_text_of(names_buf.data + off);
        off += names[i].size + 1;
      }
      if ((st = datamunge_plot_x_ticks(p, sizes, ns, names, ns)) != DATAMUNGE_OK) goto done;
    }
  }
  datamunge_text_appendf(&t, "%s", "");
  datamunge_text_append(&t, criterion);
  datamunge_text_appendf(&t, " by model");
  if ((st = mix_set_buffer(p, DATAMUNGE_PLOT_TITLE, &t, who)) != DATAMUNGE_OK) goto done;
  datamunge_text_appendf(&t, "best: ");
  datamunge_text_append(&t, best->family);
  datamunge_text_appendf(&t, " at ");
  mix_append_value(&t, best->size, 4);
  datamunge_text_appendf(&t, " (");
  datamunge_text_append(&t, criterion);
  datamunge_text_appendf(&t, " ");
  mix_append_value(&t, best->score, 4);
  datamunge_text_appendf(&t, ")");
  if (runner) {
    datamunge_text_appendf(&t, "; next family ");
    datamunge_text_append(&t, runner->family);
    datamunge_text_appendf(&t, " at ");
    mix_append_value(&t, runner->size, 4);
    datamunge_text_appendf(&t, ", ");
    mix_append_value(&t, fabs(runner->score - best->score), 4);
    datamunge_text_appendf(&t, " %s", lower ? "higher" : "lower");
  }
  if ((st = mix_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &t, who)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, size_label)) != DATAMUNGE_OK) goto done;
  datamunge_text_append(&t, criterion);
  datamunge_text_appendf(&t, " (%s is better)", lower ? "lower" : "higher");
  st = mix_set_buffer(p, DATAMUNGE_PLOT_Y_LABEL, &t, who);
done:
  datamunge_text_buffer_free(&names_buf);
  datamunge_text_buffer_free(&t);
  datamunge_free(names);
  datamunge_free(sizes);
  datamunge_free(ys);
  datamunge_free(xs);
  datamunge_free(key);
  datamunge_free(sidx);
  datamunge_free(tmp);
  datamunge_free(idx);
  datamunge_free(first_of);
  datamunge_free(family_of);
  return st;
}

datamunge_status datamunge_stats_classification_uncertainty(datamunge_cmat_f64 r, double* u) {
  size_t i, k;
  for (i = 0; i < r.rows; ++i) {
    double m = -INFINITY;
    for (k = 0; k < r.cols; ++k) {
      const double v = mix_at(r, i, k);
      m = m < v ? v : m;
    }
    u[i] = 1 - m;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_classification_uncertainty(datamunge_plot_PlotBuilder* p, const double* x,
                                                                 size_t nx, const double* y, size_t ny,
                                                                 datamunge_cmat_f64 resp, double threshold,
                                                                 datamunge_text x_label, datamunge_text y_label) {
  static const char who[] = "plot_classification_uncertainty";
  static const datamunge_plot_RGB halo = {234, 88, 12, 0.3};
  double *u = NULL, *rx, *ry, *rr, top, largest;
  size_t *lab = NULL, i, k, m, above = 0;
  datamunge_text_buffer t = {0};
  char fv[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_status st = DATAMUNGE_OK;
  if (resp.cols < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_classification_uncertainty: need at least two components");
  if (ny != nx || resp.rows != nx)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "plot_classification_uncertainty: x, y and responsibilities must match");
  if (nx > SIZE_MAX / sizeof(double) / 4) return mix_oom(who);
  u = (double*)datamunge_alloc((nx ? 4 * nx : 1) * sizeof(double));
  lab = (size_t*)datamunge_alloc((nx ? nx : 1) * sizeof(size_t));
  if (!u || !lab) {
    st = mix_oom(who);
    goto done;
  }
  rx = u + nx, ry = rx + nx, rr = ry + nx;
  datamunge_stats_classification_uncertainty(resp, u);
  mix_map_labels(resp, lab);
  top = 1 - 1.0 / (double)resp.cols;
  datamunge_plot_format_value(threshold, 3, fv, sizeof fv);
  /* Halos first, so the coloured markers sit on top of them. */
  for (i = 0, m = 0; i < nx; ++i)
    if (u[i] > threshold) rx[m] = x[i], ry[m] = y[i], rr[m] = 2 + 10 * u[i] / top + 4, ++m, ++above;
  if (m) {
    datamunge_text_appendf(&t, "uncertainty > %s", fv);
    if (t.failed) {
      st = mix_oom(who);
      goto done;
    }
    st = datamunge_plot_bubbles(p, rx, m, ry, m, rr, m, datamunge_text_n(t.data, t.size), halo);
    datamunge_text_buffer_free(&t);
    if (st != DATAMUNGE_OK) goto done;
  }
  for (k = 0; k < resp.cols; ++k) {
    for (i = 0, m = 0; i < nx; ++i)
      if (lab[i] == k) rx[m] = x[i], ry[m] = y[i], rr[m] = 2 + 10 * u[i] / top, ++m;
    if (!m) continue;
    datamunge_text_appendf(&t, "component %zu", k + 1);
    if (t.failed) {
      st = mix_oom(who);
      goto done;
    }
    st = datamunge_plot_bubbles(p, rx, m, ry, m, rr, m, datamunge_text_n(t.data, t.size),
                                datamunge_plot_tint(mix_colour(k), 0.15));
    datamunge_text_buffer_free(&t);
    if (st != DATAMUNGE_OK) goto done;
  }
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Classification uncertainty"))) !=
      DATAMUNGE_OK)
    goto done;
  largest = 0.0;
  if (nx) {
    largest = u[0];
    for (i = 1; i < nx; ++i)
      if (largest < u[i]) largest = u[i];
  }
  datamunge_text_appendf(&t, "%zu of %zu points with uncertainty above %s; largest ", above, nx, fv);
  {
    char fl[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
    datamunge_plot_format_value(largest, 3, fl, sizeof fl);
    datamunge_text_append(&t, datamunge_text_of(fl));
  }
  if ((st = mix_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &t, who)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, x_label)) != DATAMUNGE_OK) goto done;
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, y_label);
done:
  datamunge_text_buffer_free(&t);
  datamunge_free(lab);
  datamunge_free(u);
  return st;
}
