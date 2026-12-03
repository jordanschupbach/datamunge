/** @file control_chart_rules.c
 *  @brief Run rules, T-squared decomposition and their plots (C port of
 *         control_chart_rules.cpp).
 */
#include <datamunge/stats/control_chart_rules.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <string.h>

#define TRY_GOTO(expr)                    \
  do {                                    \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

static const datamunge_plot_RGB kBlue = {37, 99, 235, 1.0};
static const datamunge_plot_RGB kRed = {220, 38, 38, 1.0};
static const datamunge_plot_RGB kGrey = {107, 114, 128, 1.0};
static const datamunge_plot_RGB kInk = {17, 24, 39, 1.0};

/** Signed zone distance of a point in sigma units. */
static double zscore(const datamunge_stats_ControlChartPoint* p, double k) {
  const double up = (p->upper - p->center) / k, down = (p->center - p->lower) / k;
  if (p->value >= p->center) return up > 0 ? (p->value - p->center) / up : (p->value > p->center ? 1e9 : 0.0);
  return down > 0 ? (p->value - p->center) / down : -1e9;
}

static int side_of(const double* z, size_t i) { return z[i] > 0 ? 1 : z[i] < 0 ? -1 : 0; }

/** k of the last m points beyond `zone` sigma on the same side as point i. */
static int k_of_m(const double* z, size_t i, size_t k, size_t m, double zone) {
  static const int signs[2] = {1, -1};
  int t;
  if (i + 1 < m) return 0;
  for (t = 0; t < 2; ++t) {
    const int s = signs[t];
    size_t c = 0, j;
    if (s * z[i] <= zone) continue; /* the completing point must itself be in the zone */
    for (j = i + 1 - m; j <= i; ++j) c += s * z[j] > zone;
    if (c >= k) return 1;
  }
  return 0;
}

static int same_side_run(const double* z, size_t i, size_t len) {
  size_t j;
  if (i + 1 < len || side_of(z, i) == 0) return 0;
  for (j = i + 1 - len; j <= i; ++j)
    if (side_of(z, j) != side_of(z, i)) return 0;
  return 1;
}

datamunge_status datamunge_stats_run_rule_violations(const datamunge_stats_ControlChartPoint* pts, size_t n,
                                                    datamunge_stats_RuleSet rules, double sigma_multiplier,
                                                    datamunge_stats_RuleViolation** out, size_t* n_out) {
  double* z = NULL;
  unsigned short* flags = NULL; /* bit r set: rule r found at the point */
  datamunge_stats_RuleViolation* v = NULL;
  size_t i, count = 0;
  int nelson;
  *out = NULL;
  *n_out = 0;
  if (!(sigma_multiplier > 0) || !isfinite(sigma_multiplier))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "run_rule_violations: sigma multiplier must be positive");
  if (n) {
    z = (double*)datamunge_alloc(n * sizeof(double));
    flags = (unsigned short*)datamunge_alloc(n * sizeof(unsigned short));
    if (!z || !flags) {
      datamunge_free(z);
      datamunge_free(flags);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "run_rule_violations: out of memory");
    }
  }
  for (i = 0; i < n; ++i) {
    if (!(pts[i].lower <= pts[i].center && pts[i].center <= pts[i].upper)) {
      datamunge_free(z);
      datamunge_free(flags);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "run_rule_violations: limits must bracket the centre line");
    }
    z[i] = zscore(&pts[i], sigma_multiplier);
    flags[i] = 0;
  }
  nelson = rules == DATAMUNGE_STATS_RULE_SET_NELSON;
#define ADD(r) (flags[i] = (unsigned short)(flags[i] | (1u << (r))))
  for (i = 0; i < n; ++i) {
    if (pts[i].outside) ADD(DATAMUNGE_STATS_RUN_RULE_BEYOND_LIMITS);
    if (k_of_m(z, i, 2, 3, 2.0)) ADD(DATAMUNGE_STATS_RUN_RULE_TWO_OF_THREE_A);
    if (k_of_m(z, i, 4, 5, 1.0)) ADD(DATAMUNGE_STATS_RUN_RULE_FOUR_OF_FIVE_B);
    if (nelson) {
      size_t j;
      if (same_side_run(z, i, 9)) ADD(DATAMUNGE_STATS_RUN_RULE_NINE_SAME_SIDE);
      if (i >= 5) {
        int inc = 1, dec = 1;
        for (j = i - 4; j <= i; ++j) {
          inc = inc && pts[j].value > pts[j - 1].value;
          dec = dec && pts[j].value < pts[j - 1].value;
        }
        if (inc || dec) ADD(DATAMUNGE_STATS_RUN_RULE_SIX_TREND);
      }
      if (i >= 13) {
        int alt = 1;
        for (j = i - 11; j <= i && alt; ++j) {
          const double a = pts[j - 1].value - pts[j - 2].value, b = pts[j].value - pts[j - 1].value;
          alt = a * b < 0;
        }
        if (alt) ADD(DATAMUNGE_STATS_RUN_RULE_FOURTEEN_ALTERNATING);
      }
      if (i >= 14) {
        int inside = 1;
        for (j = i - 14; j <= i; ++j) inside = inside && fabs(z[j]) < 1;
        if (inside) ADD(DATAMUNGE_STATS_RUN_RULE_FIFTEEN_C);
      }
      if (i >= 7) {
        int outside = 1;
        for (j = i - 7; j <= i; ++j) outside = outside && fabs(z[j]) > 1;
        if (outside) ADD(DATAMUNGE_STATS_RUN_RULE_EIGHT_OUTSIDE_C);
      }
    } else if (same_side_run(z, i, 8)) {
      ADD(DATAMUNGE_STATS_RUN_RULE_EIGHT_SAME_SIDE);
    }
  }
#undef ADD
  for (i = 0; i < n; ++i) {
    int r;
    for (r = 1; r <= 9; ++r) count += (flags[i] >> r) & 1u;
  }
  if (count) {
    size_t k = 0;
    v = (datamunge_stats_RuleViolation*)datamunge_alloc(count * sizeof *v);
    if (!v) {
      datamunge_free(z);
      datamunge_free(flags);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "run_rule_violations: out of memory");
    }
    for (i = 0; i < n; ++i) {
      int r;
      for (r = 1; r <= 9; ++r)
        if ((flags[i] >> r) & 1u) {
          v[k].position = i;
          v[k].rule = (datamunge_stats_RunRule)r;
          ++k;
        }
    }
  }
  datamunge_free(z);
  datamunge_free(flags);
  *out = v;
  *n_out = count;
  return DATAMUNGE_OK;
}

static datamunge_status set_text(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f, const char* s) {
  return datamunge_plot_set_text(p, f, datamunge_text_of(s));
}

static datamunge_status buffer_status(const datamunge_text_buffer* b, const char* who) {
  return b->failed ? datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", who) : DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_run_rules(datamunge_plot_PlotBuilder* p, datamunge_text title,
                                               datamunge_text statistic, const datamunge_stats_ControlChartPoint* pts,
                                               size_t n, datamunge_stats_RuleSet rules, double sigma_multiplier) {
  static const datamunge_plot_RGB zone_color = {148, 163, 184, 0.8};
  const datamunge_text empty = {"", 0};
  datamunge_stats_RuleViolation* v = NULL;
  size_t nv = 0, i, r, n_labels = 0;
  double *buf = NULL, *x, *y, *c, *lo, *hi, *zones[4], *sx, *sy;
  datamunge_text_buffer label = {0}, text = {0};
  datamunge_status st;
  const double k = sigma_multiplier;
  double ylo, yhi, span;
  int used[10] = {0};
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_run_rules: empty chart");
  DATAMUNGE_TRY(datamunge_stats_run_rule_violations(pts, n, rules, sigma_multiplier, &v, &nv));
  buf = (double*)datamunge_alloc(11 * n * sizeof(double));
  if (!buf) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_run_rules: out of memory");
    goto done;
  }
  x = buf, y = buf + n, c = buf + 2 * n, lo = buf + 3 * n, hi = buf + 4 * n;
  for (r = 0; r < 4; ++r) zones[r] = buf + (5 + r) * n;
  sx = buf + 9 * n, sy = buf + 10 * n;
  for (i = 0; i < n; ++i) {
    const datamunge_stats_ControlChartPoint* q = &pts[i];
    const double up = (q->upper - q->center) / k, down = (q->center - q->lower) / k;
    x[i] = (double)q->index, y[i] = q->value, c[i] = q->center, lo[i] = q->lower, hi[i] = q->upper;
    zones[0][i] = q->center + up, zones[1][i] = q->center + 2 * up;
    zones[2][i] = q->center - down, zones[3][i] = q->center - 2 * down;
  }
  TRY_GOTO(datamunge_plot_line(p, x, n, hi, n, datamunge_text_of("control limits"), kRed, 1.6));
  TRY_GOTO(datamunge_plot_line(p, x, n, lo, n, empty, kRed, 1.6));
  TRY_GOTO(datamunge_plot_line(p, x, n, c, n, datamunge_text_of("centre"), kInk, 1.2));
  for (r = 0; r < 4; ++r) TRY_GOTO(datamunge_plot_line(p, x, n, zones[r], n, empty, zone_color, 0.8));
  TRY_GOTO(datamunge_plot_line(p, x, n, y, n, empty, kGrey, 1.2));
  TRY_GOTO(datamunge_plot_points(p, x, n, y, n, empty, kBlue, 4));
  for (i = 0; i < nv; ++i) used[v[i].rule] = 1;
  /* min_element / max_element, then folded with the values. */
  ylo = lo[0], yhi = hi[0];
  for (i = 1; i < n; ++i) {
    if (lo[i] < ylo) ylo = lo[i];
    if (yhi < hi[i]) yhi = hi[i];
  }
  for (i = 0; i < n; ++i) {
    ylo = y[i] < ylo ? y[i] : ylo;
    yhi = yhi < y[i] ? y[i] : yhi;
  }
  span = yhi - ylo;
  for (i = 0; i < nv;) {
    const size_t pos = v[i].position;
    size_t j = i;
    datamunge_text_buffer_free(&label);
    for (; j < nv && v[j].position == pos; ++j) {
      if (j > i) datamunge_text_append(&label, datamunge_text_of(","));
      if (v[j].rule == 9)
        datamunge_text_append(&label, datamunge_text_of("8s"));
      else
        datamunge_text_appendf(&label, "%d", (int)v[j].rule);
    }
    TRY_GOTO(buffer_status(&label, "plot_run_rules"));
    sx[n_labels] = x[pos], sy[n_labels] = y[pos], ++n_labels;
    TRY_GOTO(datamunge_plot_text(p, x[pos], y[pos] + 0.07 * span, datamunge_text_n(label.data, label.size), kRed, 10,
                                 0.5));
    i = j;
  }
  if (n_labels) TRY_GOTO(datamunge_plot_points(p, sx, n_labels, sy, n_labels, empty, kRed, 7));
  datamunge_text_append(&text, title);
  datamunge_text_append(&text, datamunge_text_of(" with run rules"));
  TRY_GOTO(buffer_status(&text, "plot_run_rules"));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_n(text.data, text.size)));
  datamunge_text_buffer_free(&text);
  datamunge_text_appendf(&text, "%s rules: %zu signalling points",
                         rules == DATAMUNGE_STATS_RULE_SET_NELSON ? "Nelson" : "Western Electric", n_labels);
  {
    int first = 1, q;
    for (q = 0; q < 10; ++q) {
      if (!used[q]) continue;
      datamunge_text_append(&text, datamunge_text_of(first ? " (rules " : ", "));
      first = 0;
      if (q == 9)
        datamunge_text_append(&text, datamunge_text_of("8 same side"));
      else
        datamunge_text_appendf(&text, "%d", q);
    }
    if (!first) datamunge_text_append(&text, datamunge_text_of(")"));
  }
  datamunge_text_append(&text, datamunge_text_of("; grey: 1\xcf\x83 and 2\xcf\x83 zones"));
  TRY_GOTO(buffer_status(&text, "plot_run_rules"));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_n(text.data, text.size)));
  TRY_GOTO(set_text(p, DATAMUNGE_PLOT_X_LABEL, "Sample"));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, statistic));
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), ylo - 0.05 * span, yhi + 0.25 * span));
  st = DATAMUNGE_OK;
done:
  datamunge_text_buffer_free(&label);
  datamunge_text_buffer_free(&text);
  datamunge_free(buf);
  datamunge_free(v);
  return st;
}

/** Quadratic form d' S^-1 d via Cholesky; S is m x m. */
static datamunge_status quad_form(const double* d, size_t m, datamunge_cmat_f64 s, double* work, double* q) {
  double* L = work;
  double* z = work + m * m;
  int ok = 0;
  size_t i;
  memset(L, 0, m * m * sizeof(double));
  DATAMUNGE_TRY(datamunge_linalg_cholesky_f64(s, datamunge_mat_f64_of(L, m, m), &ok));
  if (!ok) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "t2_decomposition: covariance must be positive definite");
  DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(L, m, m), 1,
                                                                 datamunge_cvec_f64_of(d, m), datamunge_vec_f64_of(z, m)));
  *q = 0;
  for (i = 0; i < m; ++i) *q += d[i] * z[i];
  return DATAMUNGE_OK;
}

#define COV(a, b) covariance.data[(ptrdiff_t)(a) * covariance.row_stride + (ptrdiff_t)(b) * covariance.col_stride]

datamunge_status datamunge_stats_t2_decomposition(const double* observation, size_t n_observation,
                                                 const double* target, size_t p, datamunge_cmat_f64 covariance,
                                                 double alpha, datamunge_stats_T2Decomposition* out,
                                                 double* unconditional, double* conditional) {
  double *buf, *d, *dr, *sr, *work;
  size_t j;
  datamunge_status st;
  if (p == 0 || n_observation != p || covariance.rows != p || covariance.cols != p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "t2_decomposition: sizes do not match");
  if (!(alpha > 0 && alpha < 1)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "t2_decomposition: alpha must lie in (0, 1)");
  /* d (p), dr (p), sr ((p-1)^2), work (p^2 + p). */
  buf = (double*)datamunge_alloc((2 * p + (p - 1) * (p - 1) + p * p + p) * sizeof(double));
  if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "t2_decomposition: out of memory");
  d = buf, dr = buf + p, sr = buf + 2 * p, work = sr + (p - 1) * (p - 1);
  for (j = 0; j < p; ++j) d[j] = observation[j] - target[j];
  TRY_GOTO(quad_form(d, p, covariance, work, &out->total));
  for (j = 0; j < p; ++j) {
    double without = 0, t;
    if (!(COV(j, j) > 0)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "t2_decomposition: covariance must be positive definite");
      goto done;
    }
    unconditional[j] = d[j] * d[j] / COV(j, j);
    if (p > 1) {
      size_t a, b, ra = 0;
      for (a = 0; a < p; ++a) {
        size_t rb = 0;
        if (a == j) continue;
        dr[ra] = d[a];
        for (b = 0; b < p; ++b) {
          if (b == j) continue;
          sr[ra * (p - 1) + rb++] = COV(a, b);
        }
        ++ra;
      }
      TRY_GOTO(quad_form(dr, p - 1, datamunge_cmat_f64_of(sr, p - 1, p - 1), work, &without));
    }
    t = out->total - without;
    conditional[j] = 0.0 < t ? t : 0.0;
  }
  TRY_GOTO(datamunge_random_chi_squared_quantile(1 - alpha, 1.0, &out->critical));
  TRY_GOTO(datamunge_random_chi_squared_quantile(1 - alpha, (double)p, &out->total_critical));
  st = DATAMUNGE_OK;
done:
  datamunge_free(buf);
  return st;
}

datamunge_status datamunge_stats_plot_t2_decomposition(datamunge_plot_PlotBuilder* p,
                                                      const datamunge_stats_T2Decomposition* dec,
                                                      const double* unconditional, size_t n_unconditional,
                                                      const double* conditional, size_t n_conditional,
                                                      const datamunge_text* names, size_t n_names,
                                                      datamunge_text title) {
  static const datamunge_plot_RGB light_red = {252, 165, 165, 1.0}, light_blue = {191, 219, 254, 1.0};
  const size_t np = n_unconditional;
  double* pos = NULL;
  char** owned = NULL;
  datamunge_text* lab = NULL;
  datamunge_text_buffer b = {0};
  double top = dec->critical;
  size_t j;
  datamunge_status st;
  char num[64];
  if (np == 0 || n_conditional != np)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_t2_decomposition: empty decomposition");
  if (n_names != 0 && n_names != np)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_t2_decomposition: one name per variable");
  pos = (double*)datamunge_alloc(np * sizeof(double));
  owned = (char**)datamunge_alloc(np * sizeof(char*));
  lab = (datamunge_text*)datamunge_alloc(np * sizeof(datamunge_text));
  if (!pos || !owned || !lab) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_t2_decomposition: out of memory");
    goto done;
  }
  memset(owned, 0, np * sizeof(char*));
  for (j = 0; j < np; ++j) {
    const double x0 = (double)j;
    const double u = unconditional[j], c = conditional[j];
    {
      const double px[4] = {x0 - 0.36, x0 - 0.02, x0 - 0.02, x0 - 0.36}, py[4] = {0, 0, u, u};
      TRY_GOTO(datamunge_plot_polygon(p, px, 4, py, 4, u > dec->critical ? light_red : light_blue, true));
    }
    {
      const double px[4] = {x0 + 0.02, x0 + 0.36, x0 + 0.36, x0 + 0.02}, py[4] = {0, 0, c, c};
      TRY_GOTO(datamunge_plot_polygon(p, px, 4, py, 4, c > dec->critical ? kRed : kBlue, true));
    }
    top = top < u ? u : top;
    top = top < c ? c : top;
    pos[j] = x0;
    if (n_names) {
      lab[j] = names[j];
    } else {
      const int len = datamunge_text_snprintf(num, sizeof num, "X%zu", j + 1);
      TRY_GOTO(datamunge_text_dup(datamunge_text_n(num, (size_t)len), &owned[j]));
      lab[j] = datamunge_text_n(owned[j], (size_t)len);
    }
  }
  for (j = 0; j < np; ++j) {
    const double x0 = (double)j;
    int len = datamunge_text_snprintf(num, sizeof num, "%.2f", unconditional[j]);
    TRY_GOTO(datamunge_plot_text(p, x0 - 0.19, unconditional[j] + 0.03 * top, datamunge_text_n(num, (size_t)len), kInk,
                                 10, 0.5));
    len = datamunge_text_snprintf(num, sizeof num, "%.2f", conditional[j]);
    TRY_GOTO(datamunge_plot_text(p, x0 + 0.19, conditional[j] + 0.03 * top, datamunge_text_n(num, (size_t)len), kInk,
                                 10, 0.5));
  }
  TRY_GOTO(datamunge_plot_abline(p, dec->critical, 0.0, kRed, 1.4));
  TRY_GOTO(datamunge_plot_x_ticks(p, pos, np, lab, np));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE,
                                   title.size ? title : datamunge_text_of("T\xc2\xb2 decomposition")));
  datamunge_text_appendf(&b, "T\xc2\xb2 %.1f (limit %.1f); light: alone, dark: given others; line %.1f", dec->total,
                         dec->total_critical, dec->critical);
  TRY_GOTO(buffer_status(&b, "plot_t2_decomposition"));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_n(b.data, b.size)));
  TRY_GOTO(set_text(p, DATAMUNGE_PLOT_X_LABEL, ""));
  TRY_GOTO(set_text(p, DATAMUNGE_PLOT_Y_LABEL, "T\xc2\xb2 term"));
  TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), -0.6, (double)np - 0.4));
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, 1.15 * top));
  st = DATAMUNGE_OK;
done:
  if (owned)
    for (j = 0; j < np; ++j) datamunge_free(owned[j]);
  datamunge_free(owned);
  datamunge_free(lab);
  datamunge_free(pos);
  datamunge_text_buffer_free(&b);
  return st;
}
