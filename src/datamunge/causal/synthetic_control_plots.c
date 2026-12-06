/** @file synthetic_control_plots.c
 *  @brief Synthetic-control paths, gaps, weights and placebos.
 */
#include <datamunge/causal/synthetic_control_plots.h>

#include <datamunge/base/alloc.h>

#include "../stats/detail/model_plot_helpers.h"

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>

/** @brief Sets one of the plot's texts from a NUL-terminated string. */
static datamunge_status sc_text(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, const char* s) {
  return datamunge_plot_set_text(p, which, datamunge_text_of(s));
}

/** @brief Sets one of the plot's texts from a printf format (numbers as in the C locale). */
static datamunge_status sc_textf(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, const char* format,
                                 ...) {
  datamunge_text_buffer buffer = {0};
  char* s = NULL;
  datamunge_status st;
  va_list args;
  va_start(args, format);
  datamunge_text_vappendf(&buffer, format, args);
  va_end(args);
  DATAMUNGE_TRY(datamunge_text_take(&buffer, &s));
  st = sc_text(p, which, s);
  datamunge_free(s);
  return st;
}

/** @brief Stable bottom-up merge sort of donor indices by decreasing weight (scratch @p tmp). */
static void sc_sort_by_weight(const double* w, size_t* idx, size_t* tmp, size_t n) {
  size_t width, lo;
  for (width = 1; width < n; width *= 2) {
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi) tmp[k++] = w[idx[b]] > w[idx[a]] ? idx[b++] : idx[a++];
      while (a < mid) tmp[k++] = idx[a++];
      while (b < hi) tmp[k++] = idx[b++];
    }
    memcpy(idx, tmp, n * sizeof(size_t));
  }
}

/** @brief The paths and gap panels. */
static datamunge_status sc_paths_gap(datamunge_plot_PlotBuilder* paths, datamunge_plot_PlotBuilder* gap,
                                     const double* t, const double* y, size_t T, size_t tp, double cut,
                                     const datamunge_causal_SyntheticControlFit* f) {
  static const datamunge_plot_RGB light = DATAMUNGE_STATS_PLOT_LIGHT, blue = DATAMUNGE_STATS_PLOT_BLUE,
                                  red = DATAMUNGE_STATS_PLOT_RED, ink = DATAMUNGE_STATS_PLOT_INK;
  double lo = 1e300, hi = -1e300, post_mean = 0;
  size_t s;
  DATAMUNGE_TRY(datamunge_plot_abline_v(paths, cut, light, 1.0));
  DATAMUNGE_TRY(datamunge_plot_line(paths, t, T, f->synthetic, T, datamunge_text_of("synthetic"), blue, 2.2));
  DATAMUNGE_TRY(datamunge_plot_line(paths, t, T, y, T, datamunge_text_of("treated"), red, 2.2));
  for (s = 0; s < T; ++s) lo = f->synthetic[s] < lo ? f->synthetic[s] : lo, hi = hi < f->synthetic[s] ? f->synthetic[s] : hi;
  for (s = 0; s < T; ++s) lo = y[s] < lo ? y[s] : lo, hi = hi < y[s] ? y[s] : hi;
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(paths), lo - 0.05 * (hi - lo),
                                                         hi + 0.3 * (hi - lo)));
  DATAMUNGE_TRY(sc_text(paths, DATAMUNGE_PLOT_TITLE, "Treated and synthetic paths"));
  DATAMUNGE_TRY(sc_text(paths, DATAMUNGE_PLOT_SUBTITLE, "vertical line: treatment"));
  DATAMUNGE_TRY(sc_text(paths, DATAMUNGE_PLOT_X_LABEL, "Period"));
  DATAMUNGE_TRY(sc_text(paths, DATAMUNGE_PLOT_Y_LABEL, "Outcome"));

  DATAMUNGE_TRY(datamunge_plot_abline(gap, 0, 0.0, ink, 1.0));
  DATAMUNGE_TRY(datamunge_plot_abline_v(gap, cut, light, 1.0));
  DATAMUNGE_TRY(datamunge_plot_line(gap, t, T, f->gap, T, datamunge_text_of(""), red, 2.2));
  for (s = tp; s < T; ++s) post_mean += f->gap[s] / (double)(T - tp);
  DATAMUNGE_TRY(sc_text(gap, DATAMUNGE_PLOT_TITLE, "Gap: treated − synthetic"));
  /* The missing post-treatment mean was a positive quiet NaN in the C++ source. */
  DATAMUNGE_TRY(sc_textf(gap, DATAMUNGE_PLOT_SUBTITLE, "RMSPE pre %.3g, post %.3g; mean post gap %.3g", f->pre_rmspe,
                         f->post_rmspe, tp < T ? post_mean : copysign(NAN, 1.0)));
  DATAMUNGE_TRY(sc_text(gap, DATAMUNGE_PLOT_X_LABEL, "Period"));
  return sc_text(gap, DATAMUNGE_PLOT_Y_LABEL, "Gap");
}

/** @brief The donor-weight panel. @p work has room for 4 J doubles, @p idx and @p labels for J
 *         entries (and @p idx for 2 J). */
static datamunge_status sc_weights(datamunge_plot_PlotBuilder* p, const datamunge_causal_SyntheticControlFit* f,
                                   const datamunge_text* names, size_t nnames, double* work, size_t* idx,
                                   datamunge_text* labels, char* digits) {
  static const datamunge_plot_RGB blue = DATAMUNGE_STATS_PLOT_BLUE;
  const size_t J = f->donor_count;
  double *wx = work, *y0 = wx + J, *x0 = y0 + J;
  size_t k = 0, i;
  for (i = 0; i < J; ++i) idx[i] = i;
  sc_sort_by_weight(f->weights, idx, idx + J, J);
  for (i = 0; i < J; ++i) {
    const size_t j = idx[i];
    if (f->weights[j] >= 0.001) {
      if (nnames == 0) {
        /* "donor <j + 1>" built into the digits area (24 bytes per donor). */
        char* d = digits + 24 * k;
        size_t len = 0, v = j + 1, a, b;
        memcpy(d, "donor ", 6);
        do d[6 + len++] = (char)('0' + v % 10), v /= 10;
        while (v);
        for (a = 6, b = 6 + len - 1; a < b; ++a, --b) {
          const char c = d[a];
          d[a] = d[b], d[b] = c;
        }
        labels[k] = datamunge_text_n(d, 6 + len);
      } else {
        labels[k] = names[j];
      }
      wx[k] = f->weights[j];
      ++k;
    }
  }
  /* Reverse the labels so the heaviest donor is at the top. */
  for (i = 0; i < k / 2; ++i) {
    const datamunge_text tmp = labels[i];
    labels[i] = labels[k - 1 - i], labels[k - 1 - i] = tmp;
  }
  for (i = 0; i < k; ++i) y0[i] = (double)(k - 1 - i), x0[i] = 0.0;
  if (k > 0) DATAMUNGE_TRY(datamunge_plot_segments(p, x0, k, y0, k, wx, k, y0, k, blue, 6.0));
  DATAMUNGE_TRY(datamunge_plot_y_tick_labels(p, labels, k));
  DATAMUNGE_TRY(sc_text(p, DATAMUNGE_PLOT_TITLE, "Donor weights"));
  DATAMUNGE_TRY(sc_textf(p, DATAMUNGE_PLOT_SUBTITLE, "%zu of %zu donors with weight ≥ 0.001", k, J));
  DATAMUNGE_TRY(sc_text(p, DATAMUNGE_PLOT_X_LABEL, "Weight"));
  DATAMUNGE_TRY(sc_text(p, DATAMUNGE_PLOT_Y_LABEL, ""));
  {
    const double top = k == 0 ? 0.0 : wx[0] * 1.1;
    DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), 0, 0.05 < top ? top : 0.05));
  }
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), -0.6, (double)k - 0.4);
}

/** @brief The placebo panel. */
static datamunge_status sc_placebos(datamunge_plot_PlotBuilder* p, const double* t, size_t T, double cut,
                                    const datamunge_causal_SyntheticControlPlacebos* r) {
  static const datamunge_plot_RGB light = DATAMUNGE_STATS_PLOT_LIGHT, red = DATAMUNGE_STATS_PLOT_RED,
                                  ink = DATAMUNGE_STATS_PLOT_INK, faint = {150, 150, 150, 0.55};
  const datamunge_causal_SyntheticControlFit* f = &r->treated;
  double lo = 0, hi = 0;
  size_t exceed = 0, i, s;
  DATAMUNGE_TRY(datamunge_plot_abline(p, 0, 0.0, ink, 1.0));
  DATAMUNGE_TRY(datamunge_plot_abline_v(p, cut, light, 1.0));
  for (i = 0; i < r->included_count; ++i) {
    const size_t j = r->included[i];
    const datamunge_causal_SyntheticControlFit* g;
    if (j >= r->placebo_count)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "vector::_M_range_check: __n (which is %zu) >= this->size() (which is %zu)",
                             j, r->placebo_count);
    g = &r->placebos[j];
    if (g->period_count != T)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_synthetic_control: placebo does not match the data");
    DATAMUNGE_TRY(datamunge_plot_line(p, t, T, g->gap, T, datamunge_text_of(""), faint, 1.0));
    for (s = 0; s < T; ++s) lo = g->gap[s] < lo ? g->gap[s] : lo, hi = hi < g->gap[s] ? g->gap[s] : hi;
    exceed += g->rmspe_ratio >= f->rmspe_ratio;
  }
  DATAMUNGE_TRY(datamunge_plot_line(p, t, T, f->gap, T, datamunge_text_of(""), red, 2.4));
  for (s = 0; s < T; ++s) lo = f->gap[s] < lo ? f->gap[s] : lo, hi = hi < f->gap[s] ? f->gap[s] : hi;
  DATAMUNGE_TRY(sc_text(p, DATAMUNGE_PLOT_TITLE, "Placebo gaps"));
  DATAMUNGE_TRY(sc_textf(p, DATAMUNGE_PLOT_SUBTITLE, "%zu of %zu placebos have RMSPE ratio ≥ treated; p = %.3f",
                         exceed, r->included_count, r->p_value));
  DATAMUNGE_TRY(sc_text(p, DATAMUNGE_PLOT_X_LABEL, "Period"));
  DATAMUNGE_TRY(sc_text(p, DATAMUNGE_PLOT_Y_LABEL, "Gap"));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), lo - 0.05 * (hi - lo),
                                                  hi + 0.05 * (hi - lo));
}

datamunge_status datamunge_causal_plot_synthetic_control(
    datamunge_plot_PlotBuilder* paths, datamunge_plot_PlotBuilder* gap, datamunge_plot_PlotBuilder* weights,
    datamunge_plot_PlotBuilder* placebos, const double* treated_outcome, size_t T, size_t tp,
    const datamunge_causal_SyntheticControlPlacebos* result, const datamunge_text* donor_names, size_t nnames,
    const double* periods, size_t nperiods) {
  const datamunge_causal_SyntheticControlFit* f = &result->treated;
  const size_t J = f->donor_count;
  double *t = NULL, *work = NULL, cut;
  size_t* idx = NULL;
  datamunge_text* labels = NULL;
  char* digits = NULL;
  size_t s;
  datamunge_status st;
  if (f->period_count != T)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_synthetic_control: result does not match the data");
  if (nnames != 0 && nnames != J)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_synthetic_control: one name per donor");
  if (nperiods != 0 && nperiods != T)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_synthetic_control: one period per row");
  if (T > SIZE_MAX / sizeof(double) - 1 || J > SIZE_MAX / 32)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_synthetic_control: out of memory");
  t = (double*)datamunge_alloc((T + 1) * sizeof(double));
  work = (double*)datamunge_alloc((3 * J + 1) * sizeof(double));
  idx = (size_t*)datamunge_alloc((2 * J + 1) * sizeof(size_t));
  labels = (datamunge_text*)datamunge_alloc((J + 1) * sizeof(datamunge_text));
  digits = (char*)datamunge_alloc(24 * J + 1);
  if (!t || !work || !idx || !labels || !digits) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_synthetic_control: out of memory");
    goto done;
  }
  for (s = 0; s < T; ++s) t[s] = nperiods == 0 ? (double)(s + 1) : periods[s];
  /* With no rows the old code read t[0] out of bounds before the path layers failed; any finite
     value gives the same error. */
  cut = T == 0 ? 0.0 : tp == 0 ? t[0] : tp >= T ? t[T - 1] : 0.5 * (t[tp - 1] + t[tp]);
  if ((st = sc_paths_gap(paths, gap, t, treated_outcome, T, tp, cut, f)) != DATAMUNGE_OK) goto done;
  if ((st = sc_weights(weights, f, donor_names, nnames, work, idx, labels, digits)) != DATAMUNGE_OK) goto done;
  st = sc_placebos(placebos, t, T, cut, result);
done:
  datamunge_free(digits);
  datamunge_free(labels);
  datamunge_free(idx);
  datamunge_free(work);
  datamunge_free(t);
  return st;
}
