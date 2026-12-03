/** @file source_separation_plots.c
 *  @brief Mixing matrices, separation quality and stacked signal traces.
 */
#include <datamunge/stats/source_separation_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>

#include <math.h>
#include <stdint.h>

/** @brief Out-of-memory error. */
static datamunge_status ss_oom(const char* who) { return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", who); }

/** @brief Element (i, j) of a matrix view. */
static double ss_at(datamunge_cmat_f64 m, size_t i, size_t j) {
  return m.data[(ptrdiff_t)i * m.row_stride + (ptrdiff_t)j * m.col_stride];
}

/** @brief The first @p rows rows of @p m. */
static datamunge_cmat_f64 ss_head(datamunge_cmat_f64 m, size_t rows) {
  m.rows = rows;
  return m;
}

/** @brief Mean of the first @p rows values of column @p c. */
static double ss_column_mean(datamunge_cmat_f64 A, size_t c, size_t rows) {
  double m = 0;
  size_t i;
  for (i = 0; i < rows; ++i) m += ss_at(A, i, c);
  return m / (double)rows;
}

/** @brief Population standard deviation of the first @p rows values of column @p c. */
static double ss_column_sd(datamunge_cmat_f64 A, size_t c, size_t rows) {
  const double m = ss_column_mean(A, c, rows);
  double s = 0;
  size_t i;
  for (i = 0; i < rows; ++i) s += (ss_at(A, i, c) - m) * (ss_at(A, i, c) - m);
  return sqrt(s / (double)rows);
}

/** @brief Labels "<prefix>1", "<prefix>2", ...: @p b holds the bytes, @p *out the views
 *         (library-allocated, room for at least one). */
static datamunge_status ss_default_names(const char* prefix, size_t k, datamunge_text_buffer* b, datamunge_text** out) {
  size_t q, off = 0;
  *out = (datamunge_text*)datamunge_alloc((k ? k : 1) * sizeof(datamunge_text));
  if (!*out) return ss_oom("default names");
  for (q = 0; q < k; ++q) {
    datamunge_text_appendf(b, "%s%zu", prefix, q + 1);
    datamunge_text_append(b, datamunge_text_n("", 1));
  }
  if (b->failed) return ss_oom("default names");
  for (q = 0; q < k; ++q) (*out)[q] = datamunge_text_of(b->data + off), off += (*out)[q].size + 1;
  return DATAMUNGE_OK;
}

/** @brief Sets one text of @p p from @p b and empties @p b. */
static datamunge_status ss_set_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which,
                                      datamunge_text_buffer* b, const char* who) {
  datamunge_status st;
  if (b->failed) {
    datamunge_text_buffer_free(b);
    return ss_oom(who);
  }
  st = datamunge_plot_set_text(p, which, datamunge_text_n(b->data, b->size));
  datamunge_text_buffer_free(b);
  return st;
}

/** @brief Appends format_value(v, digits). */
static void ss_fv(datamunge_text_buffer* b, double v, int digits) {
  char buf[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_plot_format_value(v, digits, buf, sizeof buf);
  datamunge_text_append(b, datamunge_text_of(buf));
}

/** @brief Row views of a row-major rows x cols array (library-allocated). */
static datamunge_cvec_f64* ss_rows(const double* z, size_t rows, size_t cols) {
  datamunge_cvec_f64* r = (datamunge_cvec_f64*)datamunge_alloc((rows ? rows : 1) * sizeof(*r));
  size_t i;
  if (r)
    for (i = 0; i < rows; ++i) r[i] = datamunge_cvec_f64_of(z + i * cols, cols);
  return r;
}

datamunge_status datamunge_stats_plot_mixing_matrix(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 A,
                                                    const datamunge_text* rn, size_t nrn, const datamunge_text* cn,
                                                    size_t ncn, datamunge_text title) {
  static const char who[] = "plot_mixing_matrix";
  datamunge_plot_RGB palette[DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE];
  datamunge_text_buffer rb = {0}, cb = {0}, t = {0};
  datamunge_text *rd = NULL, *cd = NULL;
  const datamunge_text *rows, *cols;
  size_t nrows, ncols, i, j, bi = 0, bj = 0;
  double *z = NULL, big = 0, half;
  datamunge_cvec_f64* zr = NULL;
  datamunge_plot_HeatmapOptions o = datamunge_plot_HeatmapOptions_default();
  datamunge_status st = DATAMUNGE_OK;
  if (A.rows == 0 || A.cols == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_mixing_matrix: empty matrix");
  if (nrn) rows = rn, nrows = nrn;
  else {
    if ((st = ss_default_names("x", A.rows, &rb, &rd)) != DATAMUNGE_OK) goto done;
    rows = rd, nrows = A.rows;
  }
  if (ncn) cols = cn, ncols = ncn;
  else {
    if ((st = ss_default_names("s", A.cols, &cb, &cd)) != DATAMUNGE_OK) goto done;
    cols = cd, ncols = A.cols;
  }
  if (nrows != A.rows || ncols != A.cols) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_mixing_matrix: label count differs from the matrix");
    goto done;
  }
  if (A.rows > SIZE_MAX / sizeof(double) / A.cols) {
    st = ss_oom(who);
    goto done;
  }
  z = (double*)datamunge_alloc(A.rows * A.cols * sizeof(double));
  zr = z ? ss_rows(z, A.rows, A.cols) : NULL;
  if (!zr) {
    st = ss_oom(who);
    goto done;
  }
  for (i = 0; i < A.rows; ++i)
    for (j = 0; j < A.cols; ++j) {
      const double v = ss_at(A, i, j);
      z[i * A.cols + j] = v;
      if (fabs(v) > big) big = fabs(v), bi = i, bj = j;
    }
  o.row_labels = rows, o.n_row_labels = nrows, o.col_labels = cols, o.n_col_labels = ncols;
  o.show_values = true, o.digits = 2, o.has_scale = true;
  half = big < 1e-12 ? 1e-12 : big;
  if ((st = datamunge_plot_diverging_colors(DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE, palette)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_ColorScale_diverging(-half, half, 0.0, palette, DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE,
                                                &o.scale)) != DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_heatmap(p, zr, A.rows, &o)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title)) != DATAMUNGE_OK) goto done;
  datamunge_text_appendf(&t, "%zu signals from %zu sources; largest |entry| ", A.rows, A.cols);
  ss_fv(&t, big, 3);
  datamunge_text_appendf(&t, " (");
  datamunge_text_append(&t, rows[bi]);
  datamunge_text_appendf(&t, ", ");
  datamunge_text_append(&t, cols[bj]);
  datamunge_text_appendf(&t, ")");
  st = ss_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &t, who);
done:
  datamunge_text_buffer_free(&t);
  datamunge_free(zr);
  datamunge_free(z);
  datamunge_free(cd);
  datamunge_free(rd);
  datamunge_text_buffer_free(&cb);
  datamunge_text_buffer_free(&rb);
  return st;
}

datamunge_status datamunge_stats_separation_matrix(datamunge_cmat_f64 S, datamunge_cmat_f64 R, double* C) {
  const size_t n = S.rows;
  size_t i, j, r;
  if (R.rows != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "separation_matrix: row counts differ");
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "separation_matrix: need at least two rows");
  for (i = 0; i < S.cols; ++i)
    for (j = 0; j < R.cols; ++j) {
      const double ms = ss_column_mean(S, i, n), mr = ss_column_mean(R, j, n);
      double sab = 0, saa = 0, sbb = 0;
      for (r = 0; r < n; ++r) {
        const double a = ss_at(S, r, i) - ms, b = ss_at(R, r, j) - mr;
        sab += a * b, saa += a * a, sbb += b * b;
      }
      C[i * R.cols + j] = saa > 0 && sbb > 0 ? sab / sqrt(saa * sbb) : 0.0;
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_amari_index(datamunge_cmat_f64 P, double* out) {
  const size_t k = P.rows;
  double total = 0;
  size_t i, j;
  if (P.cols != k || k < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "amari_index: need a square matrix with k >= 2");
  for (i = 0; i < k; ++i) {
    double s = 0, m = 0;
    for (j = 0; j < k; ++j) {
      const double a = fabs(ss_at(P, i, j));
      s += a, m = m < a ? a : m;
    }
    if (m == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "amari_index: zero row");
    total += s / m - 1;
  }
  for (j = 0; j < k; ++j) {
    double s = 0, m = 0;
    for (i = 0; i < k; ++i) {
      const double a = fabs(ss_at(P, i, j));
      s += a, m = m < a ? a : m;
    }
    if (m == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "amari_index: zero column");
    total += s / m - 1;
  }
  *out = total / (2.0 * (double)k * (double)(k - 1));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_separation_matrix(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 S,
                                                        datamunge_cmat_f64 R, datamunge_text title) {
  static const char who[] = "plot_separation_matrix";
  datamunge_plot_RGB palette[DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE];
  const size_t k = S.cols, m = R.cols;
  double *C = NULL, amari;
  datamunge_cvec_f64* zr = NULL;
  datamunge_text_buffer rb = {0}, cb = {0}, matched = {0}, t = {0};
  datamunge_text *rn = NULL, *cn = NULL;
  datamunge_plot_HeatmapOptions o = datamunge_plot_HeatmapOptions_default();
  size_t i, j;
  datamunge_status st = DATAMUNGE_OK;
  if (k && m > SIZE_MAX / sizeof(double) / k) return ss_oom(who);
  C = (double*)datamunge_alloc((k && m ? k * m : 1) * sizeof(double));
  if (!C) return ss_oom(who);
  if ((st = datamunge_stats_separation_matrix(S, R, C)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_stats_amari_index(datamunge_cmat_f64_of(C, k, m), &amari)) != DATAMUNGE_OK) goto done;
  zr = ss_rows(C, k, m);
  if (!zr) {
    st = ss_oom(who);
    goto done;
  }
  for (i = 0; i < k; ++i) {
    double mx = 0;
    for (j = 0; j < m; ++j) {
      const double a = fabs(C[i * m + j]);
      mx = mx < a ? a : mx;
    }
    if (i) datamunge_text_appendf(&matched, ", ");
    ss_fv(&matched, mx, 3);
  }
  if ((st = ss_default_names("source ", k, &rb, &rn)) != DATAMUNGE_OK) goto done;
  if ((st = ss_default_names("comp. ", m, &cb, &cn)) != DATAMUNGE_OK) goto done;
  o.row_labels = rn, o.n_row_labels = k, o.col_labels = cn, o.n_col_labels = m;
  o.show_values = true, o.digits = 2, o.has_scale = true, o.color_bar_label = datamunge_text_of("r");
  if ((st = datamunge_plot_diverging_colors(DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE, palette)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_ColorScale_diverging(-1.0, 1.0, 0.0, palette, DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE,
                                                &o.scale)) != DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_heatmap(p, zr, k, &o)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title)) != DATAMUNGE_OK) goto done;
  datamunge_text_appendf(&t, "Amari index ");
  ss_fv(&t, amari, 3);
  datamunge_text_appendf(&t, "; matched |r| ");
  datamunge_text_append(&t, datamunge_text_n(matched.data, matched.size));
  if (matched.failed) t.failed = 1;
  st = ss_set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &t, who);
done:
  datamunge_text_buffer_free(&t);
  datamunge_free(cn);
  datamunge_free(rn);
  datamunge_text_buffer_free(&cb);
  datamunge_text_buffer_free(&rb);
  datamunge_text_buffer_free(&matched);
  datamunge_free(zr);
  datamunge_free(C);
  return st;
}

datamunge_status datamunge_stats_plot_signal_stack(datamunge_plot_PlotBuilder* p, const double* time, size_t n_time,
                                                   datamunge_cmat_f64 X, const datamunge_text* nm, size_t n_nm,
                                                   datamunge_text title) {
  static const char who[] = "plot_signal_stack";
  const datamunge_plot_RGB* pal = NULL;
  const size_t npal = datamunge_plot_class_palette(&pal);
  datamunge_text_buffer nb = {0};
  datamunge_text *dn = NULL, *labels = NULL;
  const datamunge_text* names;
  size_t n_names, c, i;
  double range = 0, step, *y = NULL, *ticks = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (n_time != X.rows) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_signal_stack: one time per row");
  if (n_nm) names = nm, n_names = n_nm;
  else {
    if ((st = ss_default_names("", X.cols, &nb, &dn)) != DATAMUNGE_OK) goto done;
    names = dn, n_names = X.cols;
  }
  if (n_names != X.cols) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_signal_stack: one name per signal");
    goto done;
  }
  for (c = 0; c < X.cols; ++c) {
    double lo = 1e300, hi = -1e300;
    for (i = 0; i < X.rows; ++i) {
      const double v = ss_at(X, i, c);
      lo = v < lo ? v : lo, hi = hi < v ? v : hi;
    }
    if (X.rows > 0) range = range < hi - lo ? hi - lo : range;
  }
  step = 1.25 * (range > 0 ? range : 1.0);
  y = (double*)datamunge_alloc((X.rows ? X.rows : 1) * sizeof(double));
  ticks = (double*)datamunge_alloc((X.cols ? X.cols : 1) * sizeof(double));
  labels = (datamunge_text*)datamunge_alloc((X.cols ? X.cols : 1) * sizeof(*labels));
  if (!y || !ticks || !labels) {
    st = ss_oom(who);
    goto done;
  }
  for (c = 0; c < X.cols; ++c) {
    const double off = step * (double)(X.cols - 1 - c); /* first signal on top */
    const double mid = X.rows ? ss_column_mean(X, c, X.rows) : 0.0;
    for (i = 0; i < X.rows; ++i) y[i] = ss_at(X, i, c) - mid + off;
    if ((st = datamunge_plot_line(p, time, n_time, y, X.rows, datamunge_text_of(""), pal[c % npal], 1.5)) !=
        DATAMUNGE_OK)
      goto done;
    /* reversed: the last signal (lowest offset) first */
    ticks[X.cols - 1 - c] = off, labels[X.cols - 1 - c] = names[c];
  }
  if ((st = datamunge_plot_y_ticks(p, ticks, X.cols, labels, X.cols)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("time"))) != DATAMUNGE_OK) goto done;
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(""));
done:
  datamunge_free(labels);
  datamunge_free(ticks);
  datamunge_free(y);
  datamunge_free(dn);
  datamunge_text_buffer_free(&nb);
  return st;
}

/** @brief Signal stack with default names "<prefix>1", ... */
static datamunge_status ss_stack_default(datamunge_plot_PlotBuilder* p, const double* t, size_t m,
                                         datamunge_cmat_f64 A, const char* prefix, const char* title) {
  datamunge_text_buffer b = {0};
  datamunge_text* names = NULL;
  datamunge_status st = ss_default_names(prefix, A.cols, &b, &names);
  if (st == DATAMUNGE_OK)
    st = datamunge_stats_plot_signal_stack(p, t, m, ss_head(A, m), names, A.cols, datamunge_text_of(title));
  datamunge_free(names);
  datamunge_text_buffer_free(&b);
  return st;
}

datamunge_status datamunge_stats_plot_source_separation(datamunge_plot_PlotBuilder* const* panels, const double* time,
                                                        size_t n_time, datamunge_cmat_f64 S, datamunge_cmat_f64 X,
                                                        datamunge_cmat_f64 R, size_t max_samples) {
  static const char who[] = "plot_source_separation";
  const size_t n = X.rows;
  const int truth = S.rows > 0;
  size_t m, k, i, j, r, step;
  double *shown = NULL, *C = NULL, *best_r = NULL;
  size_t* match = NULL;
  unsigned char *used_s = NULL, *used_r = NULL;
  datamunge_text_buffer names = {0}, sub = {0}, tmp = {0};
  datamunge_text* rnames = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (n_time != n || R.rows != n || (truth && S.rows != n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_source_separation: row counts differ");
  if (truth && S.cols != R.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_source_separation: source and component counts differ");
  m = n < max_samples ? n : max_samples, k = R.cols;
  if (k && n > SIZE_MAX / sizeof(double) / k) return ss_oom(who);
  if (k > SIZE_MAX / sizeof(double) / (k ? k : 1)) return ss_oom(who);
  shown = (double*)datamunge_alloc((n && k ? n * k : 1) * sizeof(double));
  rnames = (datamunge_text*)datamunge_alloc((k ? k : 1) * sizeof(*rnames));
  if (!shown || !rnames) {
    st = ss_oom(who);
    goto done;
  }
  if (truth) {
    /* Greedy one-to-one matching by |r|, then the source's sign, mean and scale. */
    C = (double*)datamunge_alloc((k ? k * k : 1) * sizeof(double));
    best_r = (double*)datamunge_alloc((k ? k : 1) * sizeof(double));
    match = (size_t*)datamunge_alloc((k ? k : 1) * sizeof(size_t));
    used_s = (unsigned char*)datamunge_alloc(k ? 2 * k : 1);
    if (!C || !best_r || !match || !used_s) {
      st = ss_oom(who);
      goto done;
    }
    used_r = used_s + k;
    if ((st = datamunge_stats_separation_matrix(S, R, C)) != DATAMUNGE_OK) goto done;
    for (i = 0; i < k; ++i) used_s[i] = used_r[i] = 0, match[i] = 0, best_r[i] = 0;
    for (step = 0; step < k; ++step) {
      double b = -1;
      size_t bi = 0, bj = 0;
      for (i = 0; i < k; ++i)
        for (j = 0; j < k; ++j)
          if (!used_s[i] && !used_r[j] && fabs(C[i * k + j]) > b) b = fabs(C[i * k + j]), bi = i, bj = j;
      used_s[bi] = used_r[bj] = 1, match[bi] = bj, best_r[bi] = C[bi * k + bj];
    }
    for (i = 0; i < k; ++i) {
      const double ms = ss_column_mean(S, i, n), ss = ss_column_sd(S, i, n);
      const double mr = ss_column_mean(R, match[i], n), sr = ss_column_sd(R, match[i], n);
      const double sign = best_r[i] < 0 ? -1.0 : 1.0;
      j = match[i];
      for (r = 0; r < n; ++r) shown[r * k + i] = ms + sign * ss * (sr > 0 ? (ss_at(R, r, j) - mr) / sr : 0.0);
      datamunge_text_appendf(&names, "comp. %zu \xe2\x86\x92 s%zu", j + 1, i + 1);
      datamunge_text_append(&names, datamunge_text_n("", 1));
      if (i) datamunge_text_appendf(&tmp, ", ");
      {
        char buf[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
        datamunge_plot_format_value(fabs(best_r[i]), 4, buf, sizeof buf);
        datamunge_text_append(&tmp, datamunge_text_of(buf));
      }
    }
    datamunge_text_appendf(&sub, "matched |r|: ");
    datamunge_text_append(&sub, datamunge_text_n(tmp.data, tmp.size));
    if (tmp.failed) sub.failed = 1;
  } else {
    for (j = 0; j < k; ++j) {
      const double mr = ss_column_mean(R, j, n), sr = ss_column_sd(R, j, n);
      for (r = 0; r < n; ++r) shown[r * k + j] = sr > 0 ? (ss_at(R, r, j) - mr) / sr : 0.0;
      datamunge_text_appendf(&names, "comp. %zu", j + 1);
      datamunge_text_append(&names, datamunge_text_n("", 1));
    }
    datamunge_text_appendf(&sub, "standardised; no true sources to match");
  }
  if (names.failed) {
    st = ss_oom(who);
    goto done;
  }
  {
    size_t off = 0;
    for (i = 0; i < k; ++i) rnames[i] = datamunge_text_of(names.data + off), off += rnames[i].size + 1;
  }
  if (truth && (st = ss_stack_default(panels[0], time, m, S, "s", "True sources")) != DATAMUNGE_OK) goto done;
  if ((st = ss_stack_default(panels[truth ? 1 : 0], time, m, X, "x", "Observed mixtures")) != DATAMUNGE_OK) goto done;
  {
    datamunge_plot_PlotBuilder* rec = panels[truth ? 2 : 1];
    const datamunge_cmat_f64 sv = datamunge_cmat_f64_of(shown, m, k);
    if ((st = datamunge_stats_plot_signal_stack(rec, time, m, sv, rnames, k,
                                                datamunge_text_of(truth ? "Recovered, matched to sources"
                                                                        : "Recovered components"))) != DATAMUNGE_OK)
      goto done;
    st = ss_set_buffer(rec, DATAMUNGE_PLOT_SUBTITLE, &sub, who);
  }
done:
  datamunge_text_buffer_free(&tmp);
  datamunge_text_buffer_free(&sub);
  datamunge_text_buffer_free(&names);
  datamunge_free(used_s);
  datamunge_free(match);
  datamunge_free(best_r);
  datamunge_free(C);
  datamunge_free(rnames);
  datamunge_free(shown);
  return st;
}
