/** @file lda.c
 *  @brief Canonical pooled LDA fitting, classification, summary and half-plane plots (C port
 *         of the C++ lda.cpp). */

#include <datamunge/stats/lda.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/plot/palette.h>

#include <math.h>
#include <string.h>

#define CHECK(expr)                    \
  do {                                 \
    st = (expr);                       \
    if (st != DATAMUNGE_OK) goto done; \
  } while (0)

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "LDA: out of memory"); }

void datamunge_stats_LDAFit_free(datamunge_stats_LDAFit* fit) {
  if (!fit) return;
  datamunge_free(fit->block);
  fit->block = NULL;
}

/* Solves L x = b for lower-triangular L (forward substitution); b is strided. */
static void forward_solve(const double* L, size_t n, const double* b, ptrdiff_t stride, double* x) {
  size_t i, j;
  for (i = 0; i < n; ++i) {
    double s = b[(ptrdiff_t)i * stride];
    for (j = 0; j < i; ++j) s -= L[i * n + j] * x[j];
    x[i] = s / L[i * n + i];
  }
}

/* Solves L^T v = y for lower-triangular L (backward substitution); y is strided. */
static void back_solve_transpose(const double* L, size_t n, const double* y, ptrdiff_t stride, double* v) {
  size_t i, j;
  for (i = n; i-- > 0;) {
    double s = y[(ptrdiff_t)i * stride];
    for (j = i + 1; j < n; ++j) s -= L[j * n + i] * v[j];
    v[i] = s / L[i * n + i];
  }
}

datamunge_status datamunge_stats_lda_fit(datamunge_cmat_f64 X, const size_t* class_index, size_t k,
                                        const datamunge_text* class_names, bool has_priors, const double* priors,
                                        size_t n_priors, datamunge_stats_LDAFit* out) {
  const size_t n = X.rows, p = X.cols;
  size_t *count = NULL, i, j, c, a, b, d, ld;
  double *block = NULL, *work = NULL, *pr, *gm, *om, *pm, *off, *sc, *pt, *W, *B, *L, *Y, *M, *vec, *val, *tmp;
  double dof_scale, eigen_total = 0.0, sqrt_dof;
  int ok = 0;
  datamunge_status st = DATAMUNGE_OK;
  if (k < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LDA: response must have at least 2 distinct classes, found %zu",
                           k);
  count = (size_t*)datamunge_calloc(k, sizeof *count);
  if (!count) return no_memory();
  for (i = 0; i < n; ++i) {
    if (class_index[i] >= k) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LDA: class code out of range");
      goto done;
    }
    ++count[class_index[i]];
  }
  if (n <= k + p) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "LDA: not enough observations (%zu) for %zu classes and %zu predictors",
                         n, k, p);
    goto done;
  }
  for (c = 0; c < k; ++c)
    if (count[c] < 2) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "LDA: class '%.*s' has fewer than 2 observations",
                           (int)class_names[c].size, class_names[c].data ? class_names[c].data : "");
      goto done;
    }
  d = p < k - 1 ? p : k - 1;
  block = (double*)datamunge_alloc((k + 2 * k * p + p + k + p * d + d + 1) * sizeof *block);
  work = (double*)datamunge_alloc((6 * p * p + 2 * p + 1) * sizeof *work);
  if (!block || !work) {
    st = no_memory();
    goto done;
  }
  pr = block, gm = pr + k, om = gm + k * p, pm = om + p, off = pm + k * p, sc = off + k, pt = sc + p * d;
  W = work, B = W + p * p, L = B + p * p, Y = L + p * p, M = Y + p * p, vec = M + p * p, val = vec + p * p,
  tmp = val + p;
  if (has_priors) {
    double sum = 0.0;
    if (n_priors != k) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LDA: priors size must equal the number of classes (%zu)", k);
      goto done;
    }
    for (c = 0; c < k; ++c) {
      if (!(priors[c] > 0.0)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LDA: priors must be strictly positive");
        goto done;
      }
      sum += priors[c];
    }
    if (fabs(sum - 1.0) > 1e-6) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LDA: priors must sum to 1");
      goto done;
    }
    for (c = 0; c < k; ++c) pr[c] = priors[c];
  } else {
    for (c = 0; c < k; ++c) pr[c] = (double)count[c] / (double)n;
  }

  for (i = 0; i < k * p; ++i) gm[i] = 0.0;
  for (j = 0; j < p; ++j) om[j] = 0.0;
  for (i = 0; i < n; ++i)
    for (j = 0; j < p; ++j) {
      gm[class_index[i] * p + j] += AT(X, i, j);
      om[j] += AT(X, i, j);
    }
  for (c = 0; c < k; ++c)
    for (j = 0; j < p; ++j) gm[c * p + j] /= (double)count[c];
  for (j = 0; j < p; ++j) om[j] /= (double)n;

  for (i = 0; i < 3 * p * p; ++i) W[i] = 0.0; /* W, B and L */
  for (i = 0; i < n; ++i) {
    const double* mean = gm + class_index[i] * p;
    for (a = 0; a < p; ++a) {
      const double da = AT(X, i, a) - mean[a];
      for (b = 0; b < p; ++b) W[a * p + b] += da * (AT(X, i, b) - mean[b]);
    }
  }
  for (c = 0; c < k; ++c)
    for (a = 0; a < p; ++a) {
      const double da = gm[c * p + a] - om[a];
      for (b = 0; b < p; ++b) B[a * p + b] += (double)count[c] * da * (gm[c * p + b] - om[b]);
    }

  CHECK(datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(W, p, p), datamunge_mat_f64_of(L, p, p), &ok));
  if (!ok) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                         "LDA: pooled within-class covariance is not positive definite "
                         "(too few observations relative to predictors, or collinear predictors)");
    goto done;
  }

  /* Bayes discriminant terms: Sigma_w = W / (n - k), so Sigma_w^-1 mu_c = (n - k) W^-1 mu_c. */
  dof_scale = (double)(n - k);
  for (c = 0; c < k; ++c) {
    double offset = 0.0;
    CHECK(datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(L, p, p), ok,
                                                           datamunge_cvec_f64_of(gm + c * p, p),
                                                           datamunge_vec_f64_of(tmp, p)));
    for (j = 0; j < p; ++j) pm[c * p + j] = dof_scale * tmp[j];
    for (j = 0; j < p; ++j) offset += gm[c * p + j] * pm[c * p + j];
    off[c] = offset;
  }

  /* Axes: B v = lambda W v reduced through W = L L^T to M y = lambda y with
   * M = L^-1 B L^-T, then v = L^-T y. */
  for (b = 0; b < p; ++b) {
    forward_solve(L, p, B + b, (ptrdiff_t)p, tmp); /* column b of B */
    for (i = 0; i < p; ++i) Y[i * p + b] = tmp[i];
  }
  for (b = 0; b < p; ++b) {
    forward_solve(L, p, Y + b * p, 1, tmp); /* row b of Y */
    for (i = 0; i < p; ++i) M[i * p + b] = tmp[i];
  }
  for (i = 0; i < p; ++i)
    for (j = i + 1; j < p; ++j) {
      const double avg = 0.5 * (M[i * p + j] + M[j * p + i]);
      M[i * p + j] = avg;
      M[j * p + i] = avg;
    }
  CHECK(datamunge_linalg_jacobi_eigen_f64(datamunge_cmat_f64_of(M, p, p), 1e-12, 100, val,
                                          datamunge_mat_f64_of(vec, p, p)));
  for (i = 0; i < p; ++i) eigen_total += val[i] < 0.0 ? 0.0 : val[i];
  sqrt_dof = sqrt(dof_scale);
  for (ld = 0; ld < d; ++ld) {
    back_solve_transpose(L, p, vec + ld, (ptrdiff_t)p, tmp); /* column ld of the eigenvectors */
    for (j = 0; j < p; ++j) sc[j * d + ld] = tmp[j] * sqrt_dof;
    pt[ld] = (eigen_total > 0.0) ? (val[ld] < 0.0 ? 0.0 : val[ld]) / eigen_total : 0.0;
  }

  out->model.classes = k, out->model.predictors = p, out->model.discriminants = d;
  out->model.priors = pr, out->model.group_means = gm, out->model.overall_mean = om;
  out->model.precision_means = pm, out->model.mahalanobis_offset = off, out->model.scaling = sc;
  out->model.proportion_of_trace = pt;
  out->block = block;
  block = NULL;
done:
  datamunge_free(count);
  datamunge_free(block);
  datamunge_free(work);
  return st;
}

datamunge_status datamunge_stats_lda_classify(const datamunge_stats_LDAModel* m, datamunge_cmat_f64 X, size_t* best,
                                             double* posterior, double* discriminants) {
  const size_t n = X.rows, k = m->classes, p = m->predictors, d = m->discriminants;
  size_t i, j, c, ld;
  double* delta;
  if (X.cols != p) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LDA: design must have %zu columns", p);
  delta = (double*)datamunge_alloc((2 * k + 1) * sizeof *delta);
  if (!delta) return no_memory();
  for (i = 0; i < n; ++i) {
    double* expd = delta + k;
    double max_delta, sum_exp = 0.0;
    size_t top = 0;
    for (c = 0; c < k; ++c) {
      double dot = 0.0;
      for (j = 0; j < p; ++j) dot += AT(X, i, j) * m->precision_means[c * p + j];
      delta[c] = dot - 0.5 * m->mahalanobis_offset[c] + log(m->priors[c]);
    }
    max_delta = delta[0];
    for (c = 1; c < k; ++c)
      if (max_delta < delta[c]) max_delta = delta[c];
    for (c = 0; c < k; ++c) {
      expd[c] = exp(delta[c] - max_delta);
      sum_exp += expd[c];
    }
    for (c = 0; c < k; ++c) {
      if (posterior) posterior[i * k + c] = expd[c] / sum_exp;
      if (delta[c] > delta[top]) top = c;
    }
    if (best) best[i] = top;
    for (ld = 0; discriminants && ld < d; ++ld) {
      double proj = 0.0;
      for (j = 0; j < p; ++j) proj += (AT(X, i, j) - m->overall_mean[j]) * m->scaling[j * d + ld];
      discriminants[i * d + ld] = proj;
    }
  }
  datamunge_free(delta);
  return DATAMUNGE_OK;
}

double datamunge_stats_lda_accuracy(const size_t* actual, const size_t* fitted, size_t n) {
  size_t i, correct = 0;
  for (i = 0; i < n; ++i)
    if (fitted[i] == actual[i]) ++correct;
  return (double)correct / (double)n;
}

datamunge_status datamunge_stats_lda_confusion(const size_t* actual, const size_t* fitted, size_t n, size_t k,
                                              double* out) {
  size_t i;
  for (i = 0; i < n; ++i)
    if (actual[i] >= k || fitted[i] >= k)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LDA: class code out of range");
  for (i = 0; i < k * k; ++i) out[i] = 0.0;
  for (i = 0; i < n; ++i) out[actual[i] * k + fitted[i]] += 1.0;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ summary */

/* A statistic in fixed notation with `precision` decimals, or %.3e for |v| >= 1e6 or
 * 0 < |v| < 1e-4; "NaN", "Inf", "-Inf" (iostream fixed/scientific). */
static const char* format_stat(double v, int precision, char* buf, size_t size) {
  const double mag = fabs(v);
  if (isnan(v)) return "NaN";
  if (isinf(v)) return v > 0 ? "Inf" : "-Inf";
  if (v != 0.0 && (mag >= 1e6 || mag < 1e-4))
    datamunge_text_snprintf(buf, size, "%.3e", v);
  else
    datamunge_text_snprintf(buf, size, "%.*f", precision, v);
  return buf;
}

size_t datamunge_stats_lda_format_stat(double v, int precision, char* buffer, size_t size) {
  char tmp[400];
  const char* t = format_stat(v, precision, tmp, sizeof tmp);
  const int n = datamunge_text_snprintf(buffer, size, "%s", t);
  return n < 0 ? 0 : (size_t)n;
}

#define TXT(t) (int)(t).size, (t).data ? (t).data : ""

datamunge_status datamunge_stats_lda_summary(const datamunge_stats_LDAModel* m, datamunge_text formula,
                                            const datamunge_text* classes, const datamunge_text* predictors,
                                            double accuracy, size_t observations, char** out) {
  const size_t k = m->classes, p = m->predictors, d = m->discriminants;
  datamunge_text_buffer o = {0};
  char buf[400];
  size_t c, j, ld;
  datamunge_text_appendf(&o, "Call:\nlda(formula = %.*s)\n\n", TXT(formula));
  datamunge_text_appendf(&o, "Prior probabilities of groups:\n");
  for (c = 0; c < k; ++c) datamunge_text_appendf(&o, "%12.*s", TXT(classes[c]));
  datamunge_text_appendf(&o, "\n");
  for (c = 0; c < k; ++c) datamunge_text_appendf(&o, "%12s", format_stat(m->priors[c], 4, buf, sizeof buf));
  datamunge_text_appendf(&o, "\n\n");

  datamunge_text_appendf(&o, "Group means:\n%14s", "");
  for (j = 0; j < p; ++j) datamunge_text_appendf(&o, "%14.*s", TXT(predictors[j]));
  datamunge_text_appendf(&o, "\n");
  for (c = 0; c < k; ++c) {
    datamunge_text_appendf(&o, "%-14.*s", TXT(classes[c]));
    for (j = 0; j < p; ++j)
      datamunge_text_appendf(&o, "%14s", format_stat(m->group_means[c * p + j], 4, buf, sizeof buf));
    datamunge_text_appendf(&o, "\n");
  }
  datamunge_text_appendf(&o, "\n");

  datamunge_text_appendf(&o, "Coefficients of linear discriminants:\n%14s", "");
  for (ld = 0; ld < d; ++ld) {
    char name[32];
    datamunge_text_snprintf(name, sizeof name, "LD%zu", ld + 1);
    datamunge_text_appendf(&o, "%14s", name);
  }
  datamunge_text_appendf(&o, "\n");
  for (j = 0; j < p; ++j) {
    datamunge_text_appendf(&o, "%-14.*s", TXT(predictors[j]));
    for (ld = 0; ld < d; ++ld) datamunge_text_appendf(&o, "%14s", format_stat(m->scaling[j * d + ld], 5, buf, sizeof buf));
    datamunge_text_appendf(&o, "\n");
  }
  datamunge_text_appendf(&o, "\n");

  datamunge_text_appendf(&o, "Proportion of trace:\n");
  for (ld = 0; ld < d; ++ld) {
    char name[32];
    datamunge_text_snprintf(name, sizeof name, "LD%zu", ld + 1);
    datamunge_text_appendf(&o, "%10s", name);
  }
  datamunge_text_appendf(&o, "\n");
  for (ld = 0; ld < d; ++ld) datamunge_text_appendf(&o, "%10s", format_stat(m->proportion_of_trace[ld], 4, buf, sizeof buf));
  datamunge_text_appendf(&o, "\n\n");

  datamunge_text_appendf(&o, "Training accuracy: %s%%  (%zu observations, %zu classes)\n",
                         format_stat(accuracy * 100.0, 2, buf, sizeof buf), observations, k);
  return datamunge_text_take(&o, out);
}

/* ------------------------------------------------------------------ plots */

/* Class colours: Tableau 10, the palette graphics::Splom uses for group_by(). */
static const datamunge_plot_RGB kSeriesColors[10] = {
    {78, 121, 167, 1.0}, {242, 142, 43, 1.0}, {225, 87, 89, 1.0},  {118, 183, 178, 1.0}, {89, 161, 79, 1.0},
    {237, 201, 72, 1.0}, {176, 122, 161, 1.0}, {255, 157, 167, 1.0}, {156, 117, 95, 1.0}, {186, 176, 172, 1.0}};

static datamunge_plot_RGB class_color(size_t c) { return kSeriesColors[c % 10]; }

/* An affine score a*u + b*v + c. */
typedef struct linear2d {
  double a, b, c;
} linear2d;

static double eval2d(linear2d f, double u, double v) { return f.a * u + f.b * v + f.c; }

/* Sutherland-Hodgman: the part of the convex polygon (px, py, n) where f >= 0, into (qx, qy). */
static size_t clip_half_plane(const double* px, const double* py, size_t n, linear2d f, double* qx, double* qy) {
  size_t i, m = 0;
  for (i = 0; i < n; ++i) {
    const size_t nx = (i + 1) % n;
    const double fp = eval2d(f, px[i], py[i]), fq = eval2d(f, px[nx], py[nx]);
    if (fp >= 0.0) qx[m] = px[i], qy[m] = py[i], ++m;
    if ((fp >= 0.0) != (fq >= 0.0)) {
      const double t = fp / (fp - fq);
      qx[m] = px[i] + t * (px[nx] - px[i]), qy[m] = py[i] + t * (py[nx] - py[i]), ++m;
    }
  }
  return m;
}

/* Padded box around nonempty points: 5% in x and 10% in y (first minimum, last maximum, as
 * std::minmax_element). */
static void padded_box(const double* xs, const double* ys, size_t n, double box[4]) {
  double x0 = xs[0], x1 = xs[0], y0 = ys[0], y1 = ys[0], dx, dy;
  size_t i;
  for (i = 1; i < n; ++i) {
    if (xs[i] < x0) x0 = xs[i];
    if (!(xs[i] < x1)) x1 = xs[i];
    if (ys[i] < y0) y0 = ys[i];
    if (!(ys[i] < y1)) y1 = ys[i];
  }
  if (x1 - x0 <= 0.0) x0 -= 1.0, x1 += 1.0;
  if (y1 - y0 <= 0.0) y0 -= 1.0, y1 += 1.0;
  dx = 0.05 * (x1 - x0), dy = 0.10 * (y1 - y0);
  box[0] = x0 - dx, box[1] = x1 + dx, box[2] = y0 - dy, box[3] = y1 + dy;
}

/* Growable boundary segments. */
typedef struct segs {
  double* v; /* 4 * cap values: x0, y0, x1, y1 blocks interleaved per segment */
  size_t n, cap;
} segs;

static datamunge_status segs_push(segs* s, double x0, double y0, double x1, double y1) {
  if (s->n == s->cap) {
    const size_t nc = s->cap ? 2 * s->cap : 16;
    double* g = (double*)datamunge_realloc(s->v, 4 * nc * sizeof *g);
    if (!g) return no_memory();
    s->v = g, s->cap = nc;
  }
  s->v[4 * s->n] = x0, s->v[4 * s->n + 1] = y0, s->v[4 * s->n + 2] = x1, s->v[4 * s->n + 3] = y1;
  ++s->n;
  return DATAMUNGE_OK;
}

/* Shades each class's region {score_k >= score_j for all j} inside the box, draws the
 * boundaries between neighbouring regions and fixes the axes to the box. */
static datamunge_status add_decision_regions(datamunge_plot_PlotBuilder* p, const linear2d* scores, size_t k,
                                             const double box[4]) {
  static const datamunge_plot_RGB edge = {75, 85, 99, 1.0};
  const double diag = hypot(box[1] - box[0], box[3] - box[2]);
  size_t cap = 8;
  double* buf = (double*)datamunge_alloc(4 * cap * sizeof *buf);
  double *rx, *ry, *tx, *ty, *cols = NULL;
  segs s = {NULL, 0, 0};
  size_t kk, j, i;
  datamunge_status st = DATAMUNGE_OK;
  if (!buf) return no_memory();
  rx = buf, ry = rx + cap, tx = ry + cap, ty = tx + cap;
  for (kk = 0; kk < k; ++kk) {
    size_t m = 4;
    datamunge_plot_RGB fill;
    rx[0] = box[0], ry[0] = box[2], rx[1] = box[1], ry[1] = box[2];
    rx[2] = box[1], ry[2] = box[3], rx[3] = box[0], ry[3] = box[3];
    for (j = 0; j < k && m >= 3; ++j) {
      linear2d f;
      double* sw;
      if (j == kk) continue;
      if (2 * m > cap) { /* a clip emits at most two vertices per edge */
        double* grown = (double*)datamunge_alloc(8 * m * sizeof *grown);
        if (!grown) {
          st = no_memory();
          goto done;
        }
        memcpy(grown, rx, m * sizeof *rx);
        memcpy(grown + 2 * m, ry, m * sizeof *ry);
        datamunge_free(buf);
        buf = grown, cap = 2 * m;
        rx = buf, ry = rx + cap, tx = ry + cap, ty = tx + cap;
      }
      f.a = scores[kk].a - scores[j].a, f.b = scores[kk].b - scores[j].b, f.c = scores[kk].c - scores[j].c;
      m = clip_half_plane(rx, ry, m, f, tx, ty);
      sw = rx, rx = tx, tx = sw;
      sw = ry, ry = ty, ty = sw;
    }
    if (m < 3) continue;
    fill = class_color(kk);
    fill.alpha = 0.14;
    CHECK(datamunge_plot_polygon(p, rx, m, ry, m, fill, true));
    /* Edges of this region lying on the line score_k = score_j are the k|j boundary. */
    for (j = kk + 1; j < k; ++j) {
      linear2d g;
      double norm;
      g.a = scores[kk].a - scores[j].a, g.b = scores[kk].b - scores[j].b, g.c = scores[kk].c - scores[j].c;
      norm = hypot(g.a, g.b);
      if (norm == 0.0) continue;
      for (i = 0; i < m; ++i) {
        const size_t q = (i + 1) % m;
        if (fabs(eval2d(g, rx[i], ry[i])) / norm <= 1e-9 * diag && fabs(eval2d(g, rx[q], ry[q])) / norm <= 1e-9 * diag)
          CHECK(segs_push(&s, rx[i], ry[i], rx[q], ry[q]));
      }
    }
  }
  if (s.n != 0) {
    double *x0, *y0, *x1, *y1;
    cols = (double*)datamunge_alloc(4 * s.n * sizeof *cols);
    if (!cols) {
      st = no_memory();
      goto done;
    }
    x0 = cols, y0 = x0 + s.n, x1 = y0 + s.n, y1 = x1 + s.n;
    for (i = 0; i < s.n; ++i) x0[i] = s.v[4 * i], y0[i] = s.v[4 * i + 1], x1[i] = s.v[4 * i + 2], y1[i] = s.v[4 * i + 3];
    CHECK(datamunge_plot_segments(p, x0, s.n, y0, s.n, x1, s.n, y1, s.n, edge, 1.5));
  }
  CHECK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), box[0], box[1]));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), box[2], box[3]));
done:
  datamunge_free(buf);
  datamunge_free(cols);
  datamunge_free(s.v);
  return st;
}

/* One scatter layer per class (training rows in order) with the class marker. */
static datamunge_status class_points(datamunge_plot_PlotBuilder* p, const double* all_x, const double* all_y,
                                     const size_t* class_index, size_t n, const datamunge_text* class_names,
                                     size_t k) {
  double* buf = (double*)datamunge_alloc((2 * n + 1) * sizeof *buf);
  size_t c, i;
  datamunge_status st = DATAMUNGE_OK;
  if (!buf) return no_memory();
  for (c = 0; c < k; ++c) {
    double *xs = buf, *ys = buf + n;
    size_t m = 0;
    for (i = 0; i < n; ++i)
      if (class_index[i] == c) xs[m] = all_x[i], ys[m] = all_y[i], ++m;
    CHECK(datamunge_plot_points(p, xs, m, ys, m, class_names[c], class_color(c), 4.0));
    CHECK(datamunge_plot_marker(p, datamunge_plot_class_marker(c)));
  }
done:
  datamunge_free(buf);
  return st;
}

datamunge_status datamunge_stats_lda_plot_discriminants(datamunge_plot_PlotBuilder* p,
                                                       const datamunge_stats_LDAModel* m,
                                                       const datamunge_text* class_names, const double* z,
                                                       const size_t* class_index, size_t n, bool decision_regions) {
  const size_t k = m->classes, d = m->discriminants, pp = m->predictors;
  const bool has_ld2 = d > 1;
  double *all = (double*)datamunge_alloc((2 * n + 1) * sizeof *all), *all_x, *all_y;
  linear2d* scores = NULL;
  size_t i, c, ld, j;
  datamunge_status st = DATAMUNGE_OK;
  if (!all) return no_memory();
  all_x = all, all_y = all + n;
  for (i = 0; i < n; ++i) all_x[i] = d > 0 ? z[i * d] : 0.0, all_y[i] = has_ld2 ? z[i * d + 1] : 0.0;
  if (decision_regions && n != 0) {
    /* In discriminant space the within-class covariance is the identity, so the score is
     * z.m_k - ||m_k||^2 / 2 + log(prior_k) + const(z), m_k the class mean on the axes shown. */
    double box[4];
    scores = (linear2d*)datamunge_alloc(k * sizeof *scores);
    if (!scores) {
      st = no_memory();
      goto done;
    }
    for (c = 0; c < k; ++c) {
      double mm[2] = {0.0, 0.0};
      for (ld = 0; ld < (d < 2 ? d : 2); ++ld)
        for (j = 0; j < pp; ++j) mm[ld] += (m->group_means[c * pp + j] - m->overall_mean[j]) * m->scaling[j * d + ld];
      scores[c].a = mm[0], scores[c].b = mm[1], scores[c].c = -0.5 * (mm[0] * mm[0] + mm[1] * mm[1]) + log(m->priors[c]);
    }
    padded_box(all_x, all_y, n, box);
    CHECK(add_decision_regions(p, scores, k, box));
  }
  CHECK(class_points(p, all_x, all_y, class_index, n, class_names, k));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Linear Discriminant Analysis")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("LD1")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(has_ld2 ? "LD2" : "(single discriminant)")));
done:
  datamunge_free(all);
  datamunge_free(scores);
  return st;
}

datamunge_status datamunge_stats_lda_plot_decision_regions(datamunge_plot_PlotBuilder* p,
                                                          const datamunge_stats_LDAModel* m,
                                                          const datamunge_text* class_names,
                                                          const datamunge_text* predictor_names,
                                                          const double* predictors, const size_t* class_index,
                                                          size_t n) {
  const size_t k = m->classes;
  double *all, *all_x, *all_y;
  linear2d* scores = NULL;
  size_t i, c;
  datamunge_status st = DATAMUNGE_OK;
  if (m->predictors != 2)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR,
                           "LDA::plot_decision_regions: the model must have exactly two predictors, not %zu",
                           m->predictors);
  all = (double*)datamunge_alloc((2 * n + 1) * sizeof *all);
  if (!all) return no_memory();
  all_x = all, all_y = all + n;
  for (i = 0; i < n; ++i) all_x[i] = predictors[2 * i], all_y[i] = predictors[2 * i + 1];
  if (n != 0) {
    double box[4];
    scores = (linear2d*)datamunge_alloc(k * sizeof *scores);
    if (!scores) {
      st = no_memory();
      goto done;
    }
    for (c = 0; c < k; ++c) {
      scores[c].a = m->precision_means[c * 2], scores[c].b = m->precision_means[c * 2 + 1];
      scores[c].c = -0.5 * m->mahalanobis_offset[c] + log(m->priors[c]);
    }
    padded_box(all_x, all_y, n, box);
    CHECK(add_decision_regions(p, scores, k, box));
  }
  CHECK(class_points(p, all_x, all_y, class_index, n, class_names, k));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("LDA decision regions")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, predictor_names[0]));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, predictor_names[1]));
done:
  datamunge_free(all);
  datamunge_free(scores);
  return st;
}
