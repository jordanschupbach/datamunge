/** @file coefficient_function_plots.c
 *  @brief Bootstrap bands and coefficient-function plots.
 */
#include <datamunge/fda/coefficient_function_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

void datamunge_fda_FunctionBand_free(datamunge_fda_FunctionBand* band) {
  if (!band) return;
  datamunge_free(band->lower);
  datamunge_free(band->upper);
  band->lower = band->upper = NULL;
  band->n = 0;
}

/** @brief Stable merge sort of @p v (ascending by <) using @p tmp. */
static void cf_sort(double* v, size_t n, double* tmp) {
  size_t width, i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      const size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
      size_t a = i, b = mid, k = i;
      while (a < mid && b < end) tmp[k++] = v[b] < v[a] ? v[b++] : v[a++];
      while (a < mid) tmp[k++] = v[a++];
      while (b < end) tmp[k++] = v[b++];
    }
    memcpy(v, tmp, n * sizeof *v);
  }
}

/** @brief Linear-interpolation quantile of the sorted @p v. */
static double cf_quantile(const double* v, size_t n, double p) {
  const double h = p * (double)(n - 1);
  const size_t lo = (size_t)floor(h);
  const size_t hi = n - 1 < lo + 1 ? n - 1 : lo + 1;
  return v[lo] + (h - (double)lo) * (v[hi] - v[lo]);
}

datamunge_status datamunge_fda_bootstrap_function_band(size_t n, datamunge_fda_Refit refit, void* user,
                                                      size_t replicates, double level, uint64_t seed,
                                                      datamunge_fda_FunctionBand* out) {
  datamunge_random_SplitMix64 rng;
  size_t* rows = NULL;
  double *draws = NULL, *col = NULL, *tmp = NULL, *lower = NULL, *upper = NULL;
  size_t ndraws = 0, m = 0, failures = 0, b, j, d;
  datamunge_status st = DATAMUNGE_OK;
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bootstrap_function_band: need at least two subjects");
  if (replicates < 10)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bootstrap_function_band: need at least 10 replicates");
  if (!(level > 0 && level < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bootstrap_function_band: level must be in (0, 1)");
  if (n > SIZE_MAX / sizeof(size_t)) return datamunge_error(DATAMUNGE_NO_MEMORY, "bootstrap_function_band: out of memory");
  datamunge_random_SplitMix64_seed(&rng, seed);
  rows = (size_t*)datamunge_alloc(n * sizeof *rows);
  if (!rows) return datamunge_error(DATAMUNGE_NO_MEMORY, "bootstrap_function_band: out of memory");
  for (b = 0; b < replicates; ++b) {
    const double* f = NULL;
    size_t fm = 0;
    bool failed = false;
    for (j = 0; j < n; ++j) rows[j] = (size_t)(datamunge_random_SplitMix64_next(&rng) % n);
    if ((st = refit(user, rows, n, &f, &fm, &failed)) != DATAMUNGE_OK) goto done;
    if (failed) {
      ++failures;
      continue;
    }
    if (ndraws == 0) {
      m = fm;
      if (m > SIZE_MAX / sizeof(double) / replicates) {
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "bootstrap_function_band: out of memory");
        goto done;
      }
      draws = (double*)datamunge_alloc((m ? m : 1) * replicates * sizeof *draws);
      if (!draws) {
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "bootstrap_function_band: out of memory");
        goto done;
      }
    } else if (fm != m) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bootstrap_function_band: refits differ in length");
      goto done;
    }
    if (m) memcpy(draws + ndraws * m, f, m * sizeof *f);
    ++ndraws;
  }
  if (ndraws < 10) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bootstrap_function_band: fewer than 10 refits succeeded");
    goto done;
  }
  col = (double*)datamunge_alloc(ndraws * sizeof *col);
  tmp = (double*)datamunge_alloc(ndraws * sizeof *tmp);
  lower = (double*)datamunge_alloc((m ? m : 1) * sizeof *lower);
  upper = (double*)datamunge_alloc((m ? m : 1) * sizeof *upper);
  if (!col || !tmp || !lower || !upper) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "bootstrap_function_band: out of memory");
    goto done;
  }
  for (j = 0; j < m; ++j) {
    for (d = 0; d < ndraws; ++d) col[d] = draws[d * m + j];
    cf_sort(col, ndraws, tmp);
    lower[j] = cf_quantile(col, ndraws, 0.5 * (1 - level));
    upper[j] = cf_quantile(col, ndraws, 0.5 * (1 + level));
  }
  out->lower = lower, out->upper = upper, out->n = m;
  out->level = level, out->replicates = ndraws, out->failures = failures;
  lower = upper = NULL;
done:
  datamunge_free(rows);
  datamunge_free(draws);
  datamunge_free(col);
  datamunge_free(tmp);
  datamunge_free(lower);
  datamunge_free(upper);
  return st;
}

/** @brief Whether the band excludes zero at @p q. */
static bool cf_off(const double* lower, const double* upper, size_t q) { return lower[q] > 0 || upper[q] < 0; }

datamunge_status datamunge_fda_plot_coefficient_function(datamunge_plot_PlotBuilder* p, const double* t, size_t m,
                                                        const double* est, size_t n_est, const double* lower,
                                                        size_t n_lower, const double* upper, size_t n_upper,
                                                        double level, const double* truth, size_t n_truth,
                                                        datamunge_text title) {
  static const datamunge_plot_RGB fill = {37, 99, 235, 0.18}, edge = {96, 165, 250, 1.0}, zero = {100, 116, 139, 1.0},
                                  orange = {234, 88, 12, 1.0}, ink = {17, 24, 39, 1.0};
  const bool has_band = n_lower != 0 || n_upper != 0;
  double lo = 0, hi = 0;
  size_t j;
  char buf[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], buf2[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_text_buffer sub = {0};
  char* s = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (m < 2 || n_est != m)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "plot_coefficient_function: need at least two points and one estimate per point");
  if (has_band && (n_lower != m || n_upper != m))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_coefficient_function: band length differs");
  if (n_truth != 0 && n_truth != m)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_coefficient_function: truth length differs");
  for (j = 0; j < m; ++j) lo = est[j] < lo ? est[j] : lo, hi = hi < est[j] ? est[j] : hi;
  if (!has_band) datamunge_text_appendf(&sub, "no band");
  if (has_band) {
    double* px = NULL;
    double covered = 0;
    size_t runs = 0;
    if (m > SIZE_MAX / 4 / sizeof(double)) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_coefficient_function: out of memory");
    px = (double*)datamunge_alloc(4 * m * sizeof *px);
    if (!px) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_coefficient_function: out of memory");
    for (j = 0; j < m; ++j) {
      px[j] = t[j], px[m + j] = t[m - 1 - j];
      px[2 * m + j] = upper[j], px[3 * m + j] = lower[m - 1 - j];
    }
    st = datamunge_plot_polygon(p, px, 2 * m, px + 2 * m, 2 * m, fill, true);
    datamunge_free(px);
    if (st != DATAMUNGE_OK) goto done;
    {
      datamunge_text_buffer label = {0};
      datamunge_plot_format_value(100 * level, 3, buf, sizeof buf);
      datamunge_text_appendf(&label, "%s%% pointwise band", buf);
      if ((st = datamunge_text_take(&label, &s)) != DATAMUNGE_OK) goto done;
      st = datamunge_plot_line(p, t, m, upper, m, datamunge_text_of(s), edge, 1.0);
      datamunge_free(s);
      s = NULL;
      if (st != DATAMUNGE_OK) goto done;
    }
    if ((st = datamunge_plot_line(p, t, m, lower, m, datamunge_text_of(""), edge, 1.0)) != DATAMUNGE_OK) goto done;
    for (j = 0; j < m; ++j) lo = lower[j] < lo ? lower[j] : lo, hi = hi < upper[j] ? upper[j] : hi;
    /* Maximal runs where the band excludes zero, measured between their end points. */
    for (j = 0; j < m; ++j) {
      size_t k;
      if (!cf_off(lower, upper, j)) continue;
      k = j;
      while (k + 1 < m && cf_off(lower, upper, k + 1) && (lower[k + 1] > 0) == (lower[j] > 0)) ++k;
      covered += t[k] - t[j];
      j = k;
      ++runs;
    }
    if (runs == 0) {
      datamunge_text_appendf(&sub, "band covers zero everywhere");
    } else {
      size_t q = 0;
      datamunge_plot_format_value(100 * covered / (t[m - 1] - t[0]), 2, buf, sizeof buf);
      datamunge_text_appendf(&sub, "band excludes zero on %s%% of the domain: ", buf);
      for (j = 0; j < m && q < 3; ++j) {
        size_t k;
        if (!cf_off(lower, upper, j)) continue;
        k = j;
        while (k + 1 < m && cf_off(lower, upper, k + 1) && (lower[k + 1] > 0) == (lower[j] > 0)) ++k;
        datamunge_plot_format_value(t[j], 3, buf, sizeof buf);
        datamunge_plot_format_value(t[k], 3, buf2, sizeof buf2);
        datamunge_text_appendf(&sub, "%s[%s, %s]", q ? ", " : "", buf, buf2);
        ++q;
        j = k;
      }
      if (runs > 3) datamunge_text_appendf(&sub, ", \xE2\x80\xA6");
    }
  }
  {
    const double zx[2] = {t[0], t[m - 1]}, zy[2] = {0.0, 0.0};
    if ((st = datamunge_plot_line(p, zx, 2, zy, 2, datamunge_text_of(""), zero, 1.0)) != DATAMUNGE_OK) goto done;
  }
  if (n_truth != 0) {
    if ((st = datamunge_plot_line(p, t, m, truth, m, datamunge_text_of("true function"), orange, 2.0)) != DATAMUNGE_OK)
      goto done;
    for (j = 0; j < m; ++j) lo = truth[j] < lo ? truth[j] : lo, hi = hi < truth[j] ? truth[j] : hi;
  }
  if ((st = datamunge_plot_line(p, t, m, est, m, datamunge_text_of("estimate"), ink, 2.4)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), lo - 0.05 * (hi - lo + 1e-12),
                                                     hi + 0.4 * (hi - lo + 1e-12))) != DATAMUNGE_OK)
    goto done;
  if ((st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_text_take(&sub, &s)) != DATAMUNGE_OK) goto done;
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(s));
  if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("t"));
  if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("\xCE\xB2(t)"));
done:
  datamunge_free(s);
  datamunge_text_buffer_free(&sub);
  return st;
}
