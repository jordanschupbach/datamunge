/** @file tukey_hsd.c
 *  @brief Studentized range distribution (after R's ptukey.c / qtukey.c ideas) and Tukey's HSD.
 */
#include <datamunge/stats/tukey_hsd.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/detail/test_common.h>

#include <math.h>
#include <string.h>

/** @brief sqrt(2). */
#define TUKEY_SQRT2 1.41421356237309504880
/** @brief log(2). */
#define TUKEY_LN2 0.693147180559945309417
/** @brief pi. */
#define TUKEY_PI 3.14159265358979323846

/** @brief Standard normal CDF at @p x. */
static double tukey_phi(double x) { return 0.5 * erfc(-x / TUKEY_SQRT2); }

/** @brief P(range of @p cc standard normals < @p w), R's wprob() with rr = 1 (infinite df). */
static double tukey_range_probability(double w, double cc) {
  enum { nleg = 12, ihalf = 6 };
  const double C1 = -30, C3 = 60, bb = 8, wlar = 3;
  static const double xleg[ihalf] = {0.981560634246719250690549090149, 0.904117256370474856678465866119,
                                     0.769902674194304687036893833213, 0.587317954286617447296702418941,
                                     0.367831498998180193752691536644, 0.125233408511468915472441369464};
  static const double aleg[ihalf] = {0.047175336386511827194615961485, 0.106939325995318430960254718194,
                                     0.160078328543346226334652529543, 0.203167426723065921749064455810,
                                     0.233492536538354808760849898925, 0.249147045813402785000562436043};
  const double qsqz = w * 0.5;
  double pr_w, blb, binc, bub, einsum = 0, cc1;
  int wincr, wi;
  if (qsqz >= bb) return 1.0;
  /* P(|Z| < w/2)^cc: every normal within w/2 of zero. */
  pr_w = 2 * tukey_phi(qsqz) - 1;
  pr_w = pr_w >= 1 ? 1 : pow(pr_w, cc);
  wincr = w > wlar ? 2 : 3;
  blb = qsqz;
  binc = (bb - qsqz) / wincr;
  bub = blb + binc;
  cc1 = cc - 1;
  for (wi = 1; wi <= wincr; ++wi) {
    double elsum = 0;
    const double a = 0.5 * (bub + blb), b = 0.5 * (bub - blb);
    int jj;
    for (jj = 1; jj <= nleg; ++jj) {
      int j;
      double xx, ac, qexpo, rinsum;
      if (ihalf < jj) {
        j = nleg - jj + 1;
        xx = xleg[j - 1];
      } else {
        j = jj;
        xx = -xleg[j - 1];
      }
      ac = a + b * xx;
      qexpo = ac * ac;
      if (qexpo > C3) break;
      rinsum = tukey_phi(ac) - tukey_phi(ac - w);
      if (rinsum >= exp(C1 / cc1)) elsum += aleg[j - 1] * exp(-0.5 * qexpo) * pow(rinsum, cc1);
    }
    einsum += elsum * (2 * b) * cc / sqrt(2 * TUKEY_PI);
    blb = bub;
    bub += binc;
  }
  pr_w += einsum;
  if (pr_w <= exp(C1)) return 0;
  return 1.0 < pr_w ? 1.0 : pr_w;
}

/** @brief Rejects fewer than two means or less than one degree of freedom. */
static datamunge_status tukey_check_range_parameters(size_t nmeans, double df) {
  if (nmeans < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "studentized range: nmeans must be at least 2");
  if (!(df >= 1)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "studentized range: df must be at least 1");
  return DATAMUNGE_OK;
}

/** @brief std::clamp(v, 0, 1). */
static double tukey_clamp01(double v) {
  const double t = v < 0.0 ? 0.0 : v;
  return 1.0 < t ? 1.0 : t;
}

/** @brief Probability or its complement. */
static double tukey_tail(int lower_tail, double p) { return lower_tail ? p : 1 - p; }

datamunge_status datamunge_stats_studentized_range_cdf(double q, size_t nmeans, double df, int lower_tail,
                                                       double* out) {
  enum { nlegq = 16, ihalfq = 8 };
  const double eps1 = -30, eps2 = 1e-14;
  static const double xlegq[ihalfq] = {0.989400934991649932596154173450, 0.944575023073232576077988415535,
                                       0.865631202387831743880467897712, 0.755404408355003033895101194847,
                                       0.617876244402643748446671764049, 0.458016777657227386342419442984,
                                       0.281603550779258913230460501460, 0.950125098376374401853193354250e-1};
  static const double alegq[ihalfq] = {0.271524594117540948517805724560e-1, 0.622535239386478928628438369944e-1,
                                       0.951585116824927848099251076022e-1, 0.124628971255533872052476282192,
                                       0.149595988816576732081501730547,    0.169156519395002538189312079030,
                                       0.182603415044923588866763667969,    0.189450610455068496285396723208};
  double cc, f2, ulen, f2lf, f21, ff4, ans = 0;
  int i;
  DATAMUNGE_TRY(tukey_check_range_parameters(nmeans, df));
  if (isnan(q)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "studentized range: q is NaN");
  if (q <= 0) {
    *out = tukey_tail(lower_tail, 0);
    return DATAMUNGE_OK;
  }
  if (!isfinite(q)) {
    *out = tukey_tail(lower_tail, 1);
    return DATAMUNGE_OK;
  }
  cc = (double)nmeans;
  if (df > 25000) {
    *out = tukey_tail(lower_tail, tukey_range_probability(q, cc));
    return DATAMUNGE_OK;
  }
  if (nmeans == 2) {
    double t = 0, upper;
    DATAMUNGE_TRY(datamunge_random_student_t_cdf(-q / TUKEY_SQRT2, df, &t));
    upper = 2 * t;
    *out = lower_tail ? 1 - upper : upper;
    return DATAMUNGE_OK;
  }

  /* Integrate wprob(q * sqrt(s/2)) against the chi density of s over (0, inf), in blocks of
   * width ulen with 16-point Gauss-Legendre, as R's ptukey.c does. */
  f2 = df * 0.5;
  ulen = df <= 100 ? 1.0 : df <= 800 ? 0.5 : df <= 5000 ? 0.25 : 0.125;
  f2lf = f2 * log(df) - df * TUKEY_LN2 - lgamma(f2) + log(ulen);
  f21 = f2 - 1;
  ff4 = df * 0.25;
  if (df < 2) {
    /* Integrate in log(u) to remove the integrable singularity at zero. For 1 <= df < 2 the
     * truncated chi-square mass is negligible at both ends. */
    static const double signs[2] = {-1.0, 1.0};
    int block, j, s;
    for (block = -80; block < 5; ++block) {
      for (j = 0; j < ihalfq; ++j) {
        for (s = 0; s < 2; ++s) {
          const double log_u = block + 0.5 * (1 + signs[s] * xlegq[j]);
          const double u = exp(log_u);
          const double density = exp(f2lf + f2 * log_u - u * ff4);
          ans += 0.5 * alegq[j] * density * tukey_tail(lower_tail, tukey_range_probability(q * sqrt(u * 0.5), cc));
        }
      }
    }
    *out = tukey_clamp01(ans);
    return DATAMUNGE_OK;
  }
  for (i = 1; i <= 50; ++i) {
    double otsum = 0;
    const double twa1 = (2 * i - 1) * ulen;
    int jj;
    for (jj = 1; jj <= nlegq; ++jj) {
      const int upper = ihalfq < jj;
      const int j = upper ? jj - ihalfq - 1 : jj - 1;
      const double u = upper ? twa1 + xlegq[j] * ulen : twa1 - xlegq[j] * ulen;
      const double t1 = f2lf + f21 * log(u) - u * ff4;
      if (t1 >= eps1) otsum += tukey_range_probability(q * sqrt(u * 0.5), cc) * alegq[j] * exp(t1);
    }
    if (i * ulen >= 1.0 && otsum <= eps2) break;
    ans += otsum;
  }
  *out = tukey_tail(lower_tail, tukey_clamp01(ans));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_studentized_range_quantile(double p, size_t nmeans, double df, double* out) {
  double lo = 0, hi = 1, c = 0;
  int it;
  DATAMUNGE_TRY(tukey_check_range_parameters(nmeans, df));
  if (!(p > 0 && p < 1)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "studentized range: p must be in (0, 1)");
  for (;;) {
    DATAMUNGE_TRY(datamunge_stats_studentized_range_cdf(hi, nmeans, df, 1, &c));
    if (!(c < p)) break;
    lo = hi;
    hi *= 2;
    if (hi > 1e6) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "studentized range: quantile out of range");
  }
  for (it = 0; it < 200 && hi - lo > 1e-10 * (1.0 < hi ? hi : 1.0); ++it) {
    const double mid = 0.5 * (lo + hi);
    DATAMUNGE_TRY(datamunge_stats_studentized_range_cdf(mid, nmeans, df, 1, &c));
    if (c < p) lo = mid;
    else hi = mid;
  }
  *out = 0.5 * (lo + hi);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_tukey_hsd_fit(const datamunge_cvec_f64* groups, size_t k, double conf_level,
                                               datamunge_stats_TukeyComparison* out, double* df_out,
                                               double* mse_out) {
  long double within_ss = 0;
  size_t total = 0, g, i, j, m = 0;
  double* means;
  double* sizes;
  double df, mse, q_crit = 0;
  datamunge_status st = DATAMUNGE_OK;
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(conf_level));
  if (k < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TukeyHSD: need at least two groups");
  for (g = 0; g < k; ++g) {
    if (groups[g].size < 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hypothesis test: too few observations");
    for (i = 0; i < groups[g].size; ++i)
      if (!isfinite(datamunge_cvec_f64_get(groups[g], i)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hypothesis test: observations must be finite");
  }
  means = (double*)datamunge_alloc(2 * k * sizeof(double));
  if (!means) return datamunge_error(DATAMUNGE_NO_MEMORY, "TukeyHSD: out of memory");
  sizes = means + k;
  for (g = 0; g < k; ++g) {
    const datamunge_cvec_f64 s = groups[g];
    long double mean = 0;
    total += s.size;
    for (i = 0; i < s.size; ++i) mean += (long double)datamunge_cvec_f64_get(s, i) / (long double)s.size;
    for (i = 0; i < s.size; ++i) {
      const double v = datamunge_cvec_f64_get(s, i);
      within_ss += (v - mean) * (v - mean);
    }
    means[g] = (double)mean;
    sizes[g] = (double)s.size;
  }
  df = (double)total - (double)k;
  if (df < 2) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TukeyHSD: need at least two residual degrees of freedom");
    goto done;
  }
  mse = (double)(within_ss / df);
  if (!(mse > 0) || !isfinite(mse)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TukeyHSD: within-group variance must be positive and finite");
    goto done;
  }
  st = datamunge_stats_studentized_range_quantile(conf_level, k, df, &q_crit);
  if (st != DATAMUNGE_OK) goto done;
  for (i = 0; i < k; ++i)
    for (j = i + 1; j < k; ++j) {
      const double diff = means[j] - means[i];
      const double se = sqrt(mse / 2 * (1 / sizes[i] + 1 / sizes[j]));
      const double width = q_crit * se;
      double pv = 0;
      st = datamunge_stats_studentized_range_cdf(fabs(diff) / se, k, df, 0, &pv);
      if (st != DATAMUNGE_OK) goto done;
      out[m].group1 = j;
      out[m].group2 = i;
      out[m].diff = diff;
      out[m].lower = diff - width;
      out[m].upper = diff + width;
      out[m].p_adjusted = pv;
      ++m;
    }
  *df_out = df;
  *mse_out = mse;
done:
  datamunge_free(means);
  return st;
}

datamunge_status datamunge_stats_tukey_hsd_plot(datamunge_plot_PlotBuilder* p,
                                                const datamunge_stats_TukeyComparisonView* c, size_t n,
                                                double conf_level, datamunge_plot_RGB significant,
                                                datamunge_plot_RGB not_significant) {
  static const datamunge_plot_RGB zero_color = {71, 85, 105, 1.0};
  static const char legend_sig[] = "significant", legend_not[] = "not significant";
  static const char xlab[] = "Differences in mean levels";
  const datamunge_text empty = {"", 0};
  const double top = (double)n - 0.4;
  char** labels = NULL;
  datamunge_text* views = NULL;
  size_t k, longest = 0;
  datamunge_status st = DATAMUNGE_OK;
  datamunge_text legend[2];
  datamunge_plot_RGB colors[2];
  char title[128];
  double left;
  {
    const double x[2] = {0.0, 0.0}, y[2] = {-0.6, top};
    DATAMUNGE_TRY(datamunge_plot_line(p, x, 2, y, 2, empty, zero_color, 1.5)); /* Zero: no difference. */
  }
  if (n) {
    labels = (char**)datamunge_alloc(n * sizeof(char*));
    views = (datamunge_text*)datamunge_alloc(n * sizeof(datamunge_text));
    if (!labels || !views) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "TukeyHSD::plot: out of memory");
      goto done;
    }
    memset(labels, 0, n * sizeof(char*));
  }
  for (k = 0; k < n; ++k) {
    const datamunge_stats_TukeyComparisonView* cmp = &c[k];
    const double y = (double)(n - 1 - k); /* First comparison on top, as R draws it. */
    const datamunge_plot_RGB color = cmp->p_adjusted < 1 - conf_level ? significant : not_significant;
    const size_t len = cmp->group1.size + 1 + cmp->group2.size;
    char* label = (char*)datamunge_alloc(len + 1);
    if (!label) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "TukeyHSD::plot: out of memory");
      goto done;
    }
    if (cmp->group1.size) memcpy(label, cmp->group1.data, cmp->group1.size);
    label[cmp->group1.size] = '-';
    if (cmp->group2.size) memcpy(label + cmp->group1.size + 1, cmp->group2.data, cmp->group2.size);
    label[len] = '\0';
    labels[n - 1 - k] = label;
    views[n - 1 - k].data = label;
    views[n - 1 - k].size = len;
    {
      const double x1[2] = {cmp->lower, cmp->upper}, y1[2] = {y, y};
      const double x2[2] = {cmp->lower, cmp->lower}, y2[2] = {y - 0.12, y + 0.12};
      const double x3[2] = {cmp->upper, cmp->upper};
      const double px = cmp->diff;
      if ((st = datamunge_plot_line(p, x1, 2, y1, 2, empty, color, 2.5)) != DATAMUNGE_OK) goto done;
      if ((st = datamunge_plot_line(p, x2, 2, y2, 2, empty, color, 2.5)) != DATAMUNGE_OK) goto done;
      if ((st = datamunge_plot_line(p, x3, 2, y2, 2, empty, color, 2.5)) != DATAMUNGE_OK) goto done;
      if ((st = datamunge_plot_points(p, &px, 1, &y, 1, empty, color, 5.0)) != DATAMUNGE_OK) goto done;
    }
  }
  /* The automatic margins don't measure text tick labels, so leave room for the longest one. */
  for (k = 0; k < n; ++k)
    if (longest < views[k].size) longest = views[k].size;
  if ((st = datamunge_plot_y_tick_labels(p, views, n)) != DATAMUNGE_OK) goto done;
  left = 7.0 * (double)longest + 30.0;
  if ((st = datamunge_plot_PlotSettings_set_margins(datamunge_plot_settings(p), 90.0 < left ? left : 90.0, 24, 72,
                                                    72)) != DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), -0.6, top)) != DATAMUNGE_OK)
    goto done;
  legend[0].data = legend_sig;
  legend[0].size = sizeof legend_sig - 1;
  legend[1].data = legend_not;
  legend[1].size = sizeof legend_not - 1;
  colors[0] = significant;
  colors[1] = not_significant;
  if ((st = datamunge_plot_legend(p, legend, 2, colors, 2)) != DATAMUNGE_OK) goto done;
  {
    const int len = datamunge_text_snprintf(title, sizeof title, "%g%% family-wise confidence level",
                                            100 * conf_level);
    datamunge_text t;
    t.data = title;
    t.size = (size_t)(len < 0 ? 0 : len);
    if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, t)) != DATAMUNGE_OK) goto done;
  }
  {
    datamunge_text t;
    t.data = xlab;
    t.size = sizeof xlab - 1;
    if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, t)) != DATAMUNGE_OK) goto done;
  }
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, empty);
done:
  if (labels)
    for (k = 0; k < n; ++k) datamunge_free(labels[k]);
  datamunge_free(labels);
  datamunge_free(views);
  return st;
}
