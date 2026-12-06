/** @file glm_plots.c
 *  @brief Native statistical kernels and panel builders for GLM diagnostics.
 */
#include <datamunge/stats/glm_plots.h>

#include "../random/random_impl.h"
#include "detail/model_plot_helpers.h"
#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/class_regions.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>
#include <datamunge/random/variates.h>
#include <datamunge/stats/beta_regression.h>
#include <datamunge/stats/dirichlet_regression.h>
#include <datamunge/stats/lowess.h>
#include <datamunge/stats/multinomial_logistic.h>
#include <datamunge/stats/ordinal_regression.h>
#include <stdlib.h>

#include <fenv.h>
#include <limits.h>
#include <math.h>
#include <string.h>

/** @brief Returns an error when diagnostic scratch space cannot be allocated. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "GLM plots: out of memory");
}

/** @brief Checks byte-count overflow before allocating a temporary array. */
static void* allocate(size_t n, size_t element_size) {
  return n > SIZE_MAX / element_size ? NULL : datamunge_alloc(n * element_size);
}

/** @brief Sets a panel's title and axis labels. */
static datamunge_status plot_titles(datamunge_plot_PlotBuilder* p, datamunge_text title, const char* x, const char* y) {
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(x)));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(y));
}

/** @brief Draws nonempty diagnostic points. */
static datamunge_status points(datamunge_plot_PlotBuilder* p, const double* x, const double* y, size_t n,
    datamunge_plot_RGB color, double diameter) {
  if (!n) return DATAMUNGE_OK;
  return datamunge_plot_points(p, x, n, y, n, (datamunge_text){0}, color, diameter);
}

/** @brief Draws an unlabeled diagnostic line. */
static datamunge_status line(datamunge_plot_PlotBuilder* p, const double* x, const double* y, size_t n,
    datamunge_plot_RGB color, double width) {
  return datamunge_plot_line(p, x, n, y, n, (datamunge_text){0}, color, width);
}

/** @brief Clips a value to closed bounds without converting NaN to an endpoint. */
static double clip(double value, double lo, double hi) {
  return value < lo ? lo : hi < value ? hi : value;
}

/** @brief Index and value for ascending diagnostic order. */
typedef struct Ranked {
  size_t index; /**< Original position. */
  double value; /**< Sort key. */
} Ranked;

/** @brief Orders numbers ascending, with missing values last. */
static inline bool value_less(double x, double y) {
  return x < y || (isnan(y) && !isnan(x));
}

/** @brief Compares the magnitudes stored with original observation indices. */
static inline bool ranked_less(Ranked x, Ranked y) {
  return value_less(x.value, y.value);
}

/** @brief Defines typed stable merge sorts with an insertion cutoff for short runs.
 *  The caller supplies scratch storage for one run so many simulations can reuse it.
 */
#define DEFINE_DIAGNOSTIC_SORT(name, type, less)                                 \
  static void name(type* values, type* scratch, size_t n) {                     \
    if (n <= 16) {                                                              \
      for (size_t i = 1; i < n; ++i) {                                          \
        const type v = values[i];                                               \
        size_t j = i;                                                           \
        while (j && less(v, values[j - 1])) {                                    \
          values[j] = values[j - 1];                                            \
          --j;                                                                  \
        }                                                                       \
        values[j] = v;                                                          \
      }                                                                         \
      return;                                                                   \
    }                                                                           \
    const size_t mid = n / 2;                                                    \
    name(values, scratch, mid);                                                  \
    name(values + mid, scratch, n - mid);                                        \
    if (!less(values[mid], values[mid - 1])) return;                              \
    memcpy(scratch, values, mid * sizeof(type));                                \
    size_t left = 0, right = mid, dest = 0;                                      \
    while (left < mid && right < n) {                                           \
      if (less(values[right], scratch[left])) values[dest++] = values[right++]; \
      else values[dest++] = scratch[left++];                                    \
    }                                                                           \
    if (left < mid) memcpy(values + dest, scratch + left, (mid - left) * sizeof(type)); \
  }

/** @brief Stably orders double precision values. */
DEFINE_DIAGNOSTIC_SORT(sort_values, double, value_less)
/** @brief Stably orders responses by their keys while carrying their indices. */
DEFINE_DIAGNOSTIC_SORT(sort_ranked, Ranked, ranked_less)
#undef DEFINE_DIAGNOSTIC_SORT

/** @brief Computes a standard normal quantile using the unit-scale distribution kernel. */
static datamunge_status normal_quantile(double probability, double* out) {
  double z;
  DATAMUNGE_TRY(datamunge_random_normal_quantile_unit(probability, &z));
  *out = 0.0 + z;
  return DATAMUNGE_OK;
}

/** @brief Tests that a populated view has storage. */
static bool valid_view(datamunge_cvec_f64 v) {
  return !v.size || v.data;
}

/** @brief Checks that all three borrowed model columns agree in length. */
static bool valid_model(const datamunge_stats_GLMResidualData* model) {
  return model && model->observed.size == model->fitted.size && model->prior_weight.size == model->fitted.size &&
      valid_view(model->observed) && valid_view(model->fitted) && valid_view(model->prior_weight);
}

void datamunge_stats_BinnedResiduals_clear(datamunge_stats_BinnedResiduals* b) {
  if (!b) return;
  datamunge_free(b->fitted);
  datamunge_free(b->size);
  *b = (datamunge_stats_BinnedResiduals){0};
}

datamunge_status datamunge_stats_binned_residuals(datamunge_cvec_f64 fitted, datamunge_cvec_f64 observed,
    size_t bins, datamunge_cvec_f64 variance, datamunge_stats_BinnedResiduals* out) {
  const size_t n = fitted.size;
  if (!out || !n || observed.size != n || (variance.size && variance.size != n) ||
      !valid_view(fitted) || !valid_view(observed) || !valid_view(variance))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "binned_residuals: sizes differ or are empty");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(datamunge_cvec_f64_get(fitted, i)) || !isfinite(datamunge_cvec_f64_get(observed, i)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "binned_residuals: values must be finite");
  for (size_t i = 0; i < variance.size; ++i)
    if (!(datamunge_cvec_f64_get(variance, i) >= 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "binned_residuals: variances must be nonnegative");
  if (!bins) bins = (size_t)floor(sqrt((double)n));
  if (bins > n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "binned_residuals: more bins than observations");

  Ranked* ranked = allocate(n, 2 * sizeof(*ranked));
  datamunge_stats_BinnedResiduals b = {0};
  b.fitted = allocate(bins, 3 * sizeof(double));
  b.size = allocate(bins, sizeof(size_t));
  if (!ranked || !b.fitted || !b.size) {
    datamunge_free(ranked);
    datamunge_stats_BinnedResiduals_clear(&b);
    return no_memory();
  }
  b.residual = b.fitted + bins;
  b.bound = b.residual + bins;
  b.count = bins;
  for (size_t i = 0; i < n; ++i)
    ranked[i] = (Ranked){i, datamunge_cvec_f64_get(fitted, i)};
  sort_ranked(ranked, ranked + n, n);
  const size_t each = n / bins, extra = n % bins;
  for (size_t g = 0, lo = 0, rem = 0; g < bins; ++g) {
    /* Advance floor((g + 1) * n / bins) without multiplying. */
    const bool carry = rem >= bins - extra;
    const size_t hi = lo + each + carry;
    rem = carry ? rem - (bins - extra) : rem + extra;
    double sf = 0, sr = 0, sv = 0;
    for (size_t k = lo; k < hi; ++k) {
      const size_t i = ranked[k].index;
      const double f = ranked[k].value, prob = clip(f, 0, 1);
      sf += f;
      sr += datamunge_cvec_f64_get(observed, i) - f;
      sv += variance.size ? datamunge_cvec_f64_get(variance, i) : prob * (1 - prob);
    }
    b.size[g] = hi - lo;
    const double m = (double)b.size[g];
    b.fitted[g] = sf / m;
    b.residual[g] = sr / m;
    b.bound[g] = 2 * sqrt(sv) / m;
    lo = hi;
  }
  datamunge_free(ranked);
  datamunge_stats_BinnedResiduals_clear(out);
  *out = b;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_glm_binned_residuals(const datamunge_stats_GLMResidualData* model,
    size_t bins, datamunge_stats_BinnedResiduals* out) {
  if (!valid_model(model))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "binned_residuals: sizes differ or are empty");
  const size_t n = model->fitted.size;
  if (!n) return datamunge_stats_binned_residuals(model->fitted, model->observed, bins, (datamunge_cvec_f64){0}, out);
  double* variance = allocate(n, sizeof(*variance));
  if (!variance) return no_memory();
  for (size_t i = 0; i < n; ++i) {
    const double mu = datamunge_cvec_f64_get(model->fitted, i);
    const double vf = datamunge_stats_glm_variance(model->family, mu);
    variance[i] = model->dispersion * vf / datamunge_cvec_f64_get(model->prior_weight, i);
  }
  const datamunge_status status = datamunge_stats_binned_residuals(model->fitted, model->observed, bins,
      datamunge_cvec_f64_of(variance, n), out);
  datamunge_free(variance);
  return status;
}

/** @brief Draws in-bound blue points and out-of-bound red points, retaining input order. */
static datamunge_status classified_points(datamunge_plot_PlotBuilder* plot, const double* x, const double* y,
    const double* lower, const double* upper, size_t n, double inside_size, double outside_size,
    size_t* outside_count) {
  double* coords = allocate(n, 4 * sizeof(double));
  if (!coords) return no_memory();
  double *ix = coords, *iy = ix + n, *ox = iy + n, *oy = ox + n;
  size_t in = 0, out = 0;
  for (size_t i = 0; i < n; ++i) {
    if (y[i] < lower[i] || y[i] > upper[i]) {
      ox[out] = x[i];
      oy[out++] = y[i];
    } else {
      ix[in] = x[i];
      iy[in++] = y[i];
    }
  }
  const datamunge_plot_RGB blue = DATAMUNGE_STATS_PLOT_BLUE, red = DATAMUNGE_STATS_PLOT_RED;
  datamunge_status status = points(plot, ix, iy, in, blue, inside_size);
  if (status == DATAMUNGE_OK) status = points(plot, ox, oy, out, red, outside_size);
  *outside_count = out;
  datamunge_free(coords);
  return status;
}

datamunge_status datamunge_stats_plot_binned_residuals(datamunge_plot_PlotBuilder* plot,
    const double* fitted, const double* residual, const double* bound, size_t n) {
  if (!n || !fitted || !residual || !bound)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_binned_residuals: no bins");
  double* neg = allocate(n, sizeof(*neg));
  if (!neg) return no_memory();
  for (size_t i = 0; i < n; ++i) neg[i] = -bound[i];
  const datamunge_plot_RGB grey = DATAMUNGE_STATS_PLOT_GREY, light = DATAMUNGE_STATS_PLOT_LIGHT;
  size_t outside = 0;
  datamunge_status status = line(plot, fitted, bound, n, grey, 1.5);
  if (status == DATAMUNGE_OK) status = line(plot, fitted, neg, n, grey, 1.5);
  if (status == DATAMUNGE_OK) status = datamunge_plot_abline(plot, 0, 0, light, 1);
  if (status == DATAMUNGE_OK)
    status = classified_points(plot, fitted, residual, neg, bound, n, 6, 6, &outside);
  datamunge_free(neg);
  DATAMUNGE_TRY(status);
  const double share = 100.0 * (double)(n - outside) / (double)n;
  char subtitle[128];
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "%zu bins; %.0f%% inside ±2 SE (about 95%% expected)", n, share);
  if (restore) (void)fesetround(rounding);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle)));
  return plot_titles(plot, datamunge_text_of("Binned residuals"), "Mean fitted value in bin", "Mean residual");
}

datamunge_status datamunge_stats_randomized_quantile_residuals(datamunge_cvec_f64 below, datamunge_cvec_f64 at,
    uint64_t seed, double* out) {
  if (below.size != at.size || !valid_view(below) || !valid_view(at) || (at.size && !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "randomized_quantile_residuals: sizes differ");
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, seed);
  for (size_t i = 0; i < at.size; ++i) {
    const double a = datamunge_cvec_f64_get(below, i), b = datamunge_cvec_f64_get(at, i);
    if (!(a >= 0 && b <= 1 && a <= b + 1e-12))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "randomized_quantile_residuals: need 0 <= F(y-) <= F(y) <= 1");
    double u = a;
    if (a < b) {
      const uint64_t word = datamunge_random_mt64_next_inline(engine.state, &engine.index);
      const double draw = ((double)(word >> 11) + 0.5) * 0x1.0p-53;
      u = a + (b - a) * draw;
    }
    double q;
    DATAMUNGE_TRY(normal_quantile(clip(u, 1e-300, 1 - 1e-16), &q));
    out[i] = clip(q, -8, 8);
  }
  return DATAMUNGE_OK;
}

/** @brief Obtains the CDF limits for one retained GLM observation. */
static datamunge_status glm_cdf(datamunge_stats_GLMFamily family, double y, double mu, double w, double phi,
    double* lo, double* hi) {
  switch (family) {
    case DATAMUNGE_STATS_GLM_BINOMIAL: {
      const double m = round(w);
      if (fabs(w - m) > 1e-8 || !(m >= 1) || m >= (double)SIZE_MAX)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
            "randomized_quantile_residuals: binomial prior weights must be whole numbers of trials");
      const size_t n = (size_t)m;
      const double counts = y * m;
      if (!(counts >= 0) || counts >= (double)LLONG_MAX)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "randomized_quantile_residuals: invalid binomial response");
      const size_t k = (size_t)llround(counts);
      DATAMUNGE_TRY(datamunge_random_binomial_cdf(k, n, mu, hi));
      *lo = 0;
      return k ? datamunge_random_binomial_cdf(k - 1, n, mu, lo) : DATAMUNGE_OK;
    }
    case DATAMUNGE_STATS_GLM_POISSON: {
      const double counts = round(y);
      if (counts >= (double)SIZE_MAX)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "randomized_quantile_residuals: invalid Poisson response");
      const size_t k = counts > 0 ? (size_t)counts : 0;
      *lo = 0;
      if (k) DATAMUNGE_TRY(datamunge_random_poisson_cdf(k - 1, mu, lo));
      return datamunge_random_poisson_cdf(k, mu, hi);
    }
    case DATAMUNGE_STATS_GLM_GAMMA:
      DATAMUNGE_TRY(datamunge_random_gamma_cdf(y, w / phi, mu * phi / w, 1, hi));
      break;
    default:
      DATAMUNGE_TRY(datamunge_random_normal_cdf(y, mu, sqrt(phi / w), hi));
      break;
  }
  *lo = *hi;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_glm_quantile_residuals(const datamunge_stats_GLMResidualData* model, uint64_t seed,
    double* out) {
  if (!valid_model(model) || (model->fitted.size && !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "randomized_quantile_residuals: sizes differ");
  const size_t n = model->fitted.size;
  if (!n) return DATAMUNGE_OK;
  double* lo = allocate(n, 2 * sizeof(double));
  if (!lo) return no_memory();
  double* hi = lo + n;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < n; ++i) {
    status = glm_cdf(model->family, datamunge_cvec_f64_get(model->observed, i),
        datamunge_cvec_f64_get(model->fitted, i), datamunge_cvec_f64_get(model->prior_weight, i),
        model->dispersion, &lo[i], &hi[i]);
    if (status != DATAMUNGE_OK) break;
  }
  if (status == DATAMUNGE_OK)
    status = datamunge_stats_randomized_quantile_residuals(datamunge_cvec_f64_of(lo, n), datamunge_cvec_f64_of(hi, n),
        seed, out);
  datamunge_free(lo);
  return status;
}

datamunge_status datamunge_stats_plot_normal_qq(datamunge_plot_PlotBuilder* plot, const double* values,
    size_t n, datamunge_text title) {
  const datamunge_plot_RGB point = DATAMUNGE_STATS_PLOT_POINT, red = DATAMUNGE_STATS_PLOT_RED;
  if (!n || !values) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normal QQ: need sample values");
  double* sorted = allocate(n, 2 * sizeof(double));
  if (!sorted) return no_memory();
  double* q = sorted + n;
  memcpy(sorted, values, n * sizeof(double));
  sort_values(sorted, q, n);
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < n; ++i) {
    status = normal_quantile(((double)i + 0.5) / (double)n, &q[i]);
    if (status != DATAMUNGE_OK) break;
  }
  if (status == DATAMUNGE_OK) status = points(plot, q, sorted, n, point, 4);
  datamunge_free(sorted);
  DATAMUNGE_TRY(status);
  DATAMUNGE_TRY(datamunge_plot_abline(plot, 0, 1, red, 1.5));
  return plot_titles(plot, title, "Normal quantile", "Residual");
}

datamunge_status datamunge_stats_plot_quantile_residuals(datamunge_plot_PlotBuilder* plot,
    const double* fitted, const double* residuals, size_t n) {
  if (n < 3 || !fitted || !residuals)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_quantile_residuals: need at least three matching values");
  const datamunge_plot_RGB point = DATAMUNGE_STATS_PLOT_POINT, grey = DATAMUNGE_STATS_PLOT_GREY,
      light = DATAMUNGE_STATS_PLOT_LIGHT, red = DATAMUNGE_STATS_PLOT_RED;
  DATAMUNGE_TRY(points(plot, fitted, residuals, n, point, 4));
  DATAMUNGE_TRY(datamunge_plot_abline(plot, 0, 0, grey, 1));
  DATAMUNGE_TRY(datamunge_plot_abline(plot, 2, 0, light, 1));
  DATAMUNGE_TRY(datamunge_plot_abline(plot, -2, 0, light, 1));
  if (n >= 4) {
    double* smooth = allocate(n, 2 * sizeof(double));
    if (!smooth) return no_memory();
    datamunge_status status = datamunge_stats_lowess(fitted, residuals, n, 2.0 / 3.0, 3, -1, smooth, smooth + n);
    if (status == DATAMUNGE_OK) status = line(plot, smooth, smooth + n, n, red, 2);
    datamunge_free(smooth);
    DATAMUNGE_TRY(status);
  }
  return plot_titles(plot, datamunge_text_of("Quantile residuals vs fitted"), "Fitted value", "Quantile residual");
}

/** @brief Interpolates a type-7 quantile of a sorted nonempty simulation sample. */
static double sorted_quantile(const double* sample, size_t n, double p) {
  const double h = p * (double)(n - 1);
  const size_t lo = (size_t)floor(h), hi = lo + (lo < n - 1);
  return sample[lo] + (h - (double)lo) * (sample[hi] - sample[lo]);
}

void datamunge_stats_HalfNormalEnvelope_clear(datamunge_stats_HalfNormalEnvelope* e) {
  if (!e) return;
  datamunge_free(e->quantile);
  datamunge_free(e->order);
  *e = (datamunge_stats_HalfNormalEnvelope){0};
}

datamunge_status datamunge_stats_half_normal_envelope(const double* residuals, size_t n,
    datamunge_stats_ResidualSimulationFn simulate, void* context, size_t simulations, double level,
    datamunge_stats_HalfNormalEnvelope* out) {
  if (!n || !residuals) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "half_normal_envelope: no residuals");
  if (simulations < 19)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "half_normal_envelope: need at least 19 simulations");
  if (!(level > 0 && level < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "half_normal_envelope: level must be in (0, 1)");
  if (!out || !simulate)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "half_normal_envelope: missing simulator or output");
  if (n > SIZE_MAX / simulations) return no_memory();
  Ranked* ranked = allocate(n, 2 * sizeof(*ranked));
  double* by_rank = allocate(n * simulations, sizeof(double));
  const size_t sort_space = n > simulations ? n : simulations;
  double* sample = allocate(sort_space, 2 * sizeof(double));
  datamunge_stats_HalfNormalEnvelope e = {0};
  e.quantile = allocate(n, 5 * sizeof(double));
  e.order = allocate(n, sizeof(size_t));
  datamunge_status status = DATAMUNGE_OK;
  if (!ranked || !by_rank || !sample || !e.quantile || !e.order) {
    status = no_memory();
    goto done;
  }
  e.observed = e.quantile + n;
  e.lower = e.observed + n;
  e.median = e.lower + n;
  e.upper = e.median + n;
  e.count = n;
  e.level = level;
  for (size_t i = 0; i < n; ++i) ranked[i] = (Ranked){i, fabs(residuals[i])};
  sort_ranked(ranked, ranked + n, n);
  const double nn = (double)n;
  for (size_t i = 0; i < n; ++i) {
    e.order[i] = ranked[i].index;
    e.observed[i] = ranked[i].value;
    status = normal_quantile(((double)(i + 1) + nn - 0.125) / (2 * nn + 0.5), &e.quantile[i]);
    if (status != DATAMUNGE_OK) goto done;
  }
  for (size_t s = 0; s < simulations; ++s) {
    status = simulate(context, s, sample, n);
    if (status != DATAMUNGE_OK) goto done;
    for (size_t i = 0; i < n; ++i) sample[i] = fabs(sample[i]);
    sort_values(sample, sample + sort_space, n);
    for (size_t i = 0; i < n; ++i) by_rank[i * simulations + s] = sample[i];
  }
  for (size_t i = 0; i < n; ++i) {
    double* row = by_rank + i * simulations;
    sort_values(row, sample + sort_space, simulations);
    e.lower[i] = sorted_quantile(row, simulations, (1 - level) / 2);
    e.median[i] = sorted_quantile(row, simulations, 0.5);
    e.upper[i] = sorted_quantile(row, simulations, (1 + level) / 2);
  }
  datamunge_stats_HalfNormalEnvelope_clear(out);
  *out = e;
  e = (datamunge_stats_HalfNormalEnvelope){0};
done:
  datamunge_free(ranked);
  datamunge_free(by_rank);
  datamunge_free(sample);
  datamunge_stats_HalfNormalEnvelope_clear(&e);
  return status;
}

/** @brief Labels up to five outside points, starting with the largest magnitude. */
static datamunge_status half_normal_labels(datamunge_plot_PlotBuilder* plot, const datamunge_stats_HalfNormalEnvelopeView* e,
    const datamunge_text* labels, size_t nlabels) {
  size_t top[5], used = 0;
  for (size_t i = 0; i < e->count; ++i) {
    if (!(e->observed[i] > e->upper[i] || e->observed[i] < e->lower[i])) continue;
    size_t j = 0;
    while (j < used && !(e->observed[i] > e->observed[top[j]])) ++j;
    if (j == 5) continue;
    if (used < 5) ++used;
    for (size_t k = used - 1; k > j; --k) top[k] = top[k - 1];
    top[j] = i;
  }
  const double dx = datamunge_stats_detail_label_offset(e->quantile, e->count);
  const datamunge_plot_RGB ink = DATAMUNGE_STATS_PLOT_INK;
  for (size_t i = 0; i < used; ++i) {
    const size_t pos = top[i], index = e->order[pos];
    if (index < nlabels)
      DATAMUNGE_TRY(datamunge_plot_text(plot, e->quantile[pos] - dx, e->observed[pos], labels[index], ink, 10, 0.5));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_half_normal(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_HalfNormalEnvelopeView* e, const datamunge_text* labels, size_t nlabels) {
  if (!e || !e->count || !e->quantile || !e->observed || !e->lower || !e->median || !e->upper ||
      (nlabels && (!labels || !e->order)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_half_normal: empty envelope");
  const size_t n = e->count;
  const datamunge_plot_RGB light = DATAMUNGE_STATS_PLOT_LIGHT, grey = DATAMUNGE_STATS_PLOT_GREY;
  DATAMUNGE_TRY(datamunge_plot_ribbon(plot, e->quantile, n, e->lower, n, e->upper, n, (datamunge_plot_RGB){37, 99, 235, 0.15}));
  DATAMUNGE_TRY(line(plot, e->quantile, e->lower, n, light, 1.2));
  DATAMUNGE_TRY(line(plot, e->quantile, e->upper, n, light, 1.2));
  DATAMUNGE_TRY(line(plot, e->quantile, e->median, n, grey, 1.2));
  size_t outside = 0;
  DATAMUNGE_TRY(classified_points(plot, e->quantile, e->observed, e->lower, e->upper, n, 4.5, 5.5, &outside));
  if (nlabels) DATAMUNGE_TRY(half_normal_labels(plot, e, labels, nlabels));
  char subtitle[128];
  const double percent = 100 * e->level;
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "%.0f%% simulated envelope; %zu of %zu points outside", percent,
      outside, n);
  if (restore) (void)fesetround(rounding);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle)));
  return plot_titles(plot, datamunge_text_of("Half-normal plot"), "Half-normal quantile", "|Residual|");
}

datamunge_stats_NB2Probability datamunge_stats_glm_nb2_parameters(double alpha) {
  if (alpha <= 0) return (datamunge_stats_NB2Probability){0};
  const double r = 1.0 / alpha;
  return (datamunge_stats_NB2Probability){r, lgamma(r), alpha, fegetround()};
}

datamunge_status datamunge_stats_glm_nb2_probability(size_t count, double mean,
    datamunge_stats_NB2Probability parameters, double* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "negative binomial probability: missing output");
  if (parameters.shape == 0 && parameters.log_gamma_shape == 0)
    return datamunge_random_poisson_pdf(count, mean, out);
  if (parameters.rounding != fegetround()) parameters = datamunge_stats_glm_nb2_parameters(parameters.alpha);
  const double r = parameters.shape, k = (double)count;
  *out = exp(lgamma(k + r) - parameters.log_gamma_shape - lgamma(k + 1) + r * log(r / (r + mean)) +
             k * log(mean / (r + mean)));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_glm_zero_augmented_probability(size_t count, double mean,
    datamunge_stats_NB2Probability parameters, double zero_probability, bool hurdle, double* out) {
  double f;
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zero augmented probability: missing output");
  DATAMUNGE_TRY(datamunge_stats_glm_nb2_probability(count, mean, parameters, &f));
  if (hurdle) {
    if (count == 0) {
      *out = zero_probability;
    } else {
      double zero;
      DATAMUNGE_TRY(datamunge_stats_glm_nb2_probability(0, mean, parameters, &zero));
      const double tail = 1 - zero;
      *out = (1 - zero_probability) * f / (tail > 1e-300 ? tail : 1e-300);
    }
  } else {
    *out = count == 0 ? zero_probability + (1 - zero_probability) * f : (1 - zero_probability) * f;
  }
  return DATAMUNGE_OK;
}

void datamunge_stats_Rootogram_clear(datamunge_stats_Rootogram* r) {
  if (!r) return;
  datamunge_free(r->count);
  *r = (datamunge_stats_Rootogram){0};
}

datamunge_status datamunge_stats_rootogram(const size_t* counts, size_t n,
    datamunge_stats_CountProbabilityFn probability, void* context, size_t max_count, datamunge_stats_Rootogram* out) {
  if (!n || !counts) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rootogram: no counts");
  if (!probability || !out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rootogram: missing probability or output");
  if (!max_count)
    for (size_t i = 0; i < n; ++i)
      if (counts[i] > max_count) max_count = counts[i];
  if (max_count == SIZE_MAX) return no_memory();
  const size_t size = max_count + 1;
  double* count = datamunge_calloc(size, 3 * sizeof(double));
  if (!count) return no_memory();
  double* observed = count + size;
  double* expected = observed + size;
  for (size_t k = 0; k < size; ++k) count[k] = (double)k;
  for (size_t i = 0; i < n; ++i) {
    if (counts[i] <= max_count) ++observed[counts[i]];
    for (size_t k = 0; k < size; ++k) {
      double p;
      const datamunge_status status = probability(context, i, k, &p);
      if (status != DATAMUNGE_OK) {
        datamunge_free(count);
        return status;
      }
      expected[k] += p;
    }
  }
  datamunge_stats_Rootogram_clear(out);
  *out = (datamunge_stats_Rootogram){count, observed, expected, size};
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_rootogram(datamunge_plot_PlotBuilder* plot, const datamunge_stats_RootogramView* r) {
  if (!r || !r->size || !r->count || !r->observed || !r->expected)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rootogram: empty rootogram");
  const size_t n = r->size;
  double* left = allocate(n, 4 * sizeof(double));
  if (!left) return no_memory();
  double *bottom = left + n, *right = bottom + n, *top = right + n;
  for (size_t k = 0; k < n; ++k) {
    const double e = sqrt(r->expected[k]), o = sqrt(r->observed[k]);
    left[k] = r->count[k] - 0.4;
    right[k] = r->count[k] + 0.4;
    top[k] = e;
    bottom[k] = e - o;
  }
  const datamunge_plot_RGB ink = DATAMUNGE_STATS_PLOT_INK, red = DATAMUNGE_STATS_PLOT_RED;
  datamunge_status status = datamunge_plot_rectangles(plot, left, n, bottom, n, right, n, top, n,
      (datamunge_text){0}, (datamunge_plot_RGB){156, 163, 175, 0.55});
  if (status == DATAMUNGE_OK) status = datamunge_plot_abline(plot, 0, 0, ink, 1.2);
  if (status == DATAMUNGE_OK) status = line(plot, r->count, top, n, red, 2);
  if (status == DATAMUNGE_OK) status = points(plot, r->count, top, n, red, 5);
  datamunge_free(left);
  DATAMUNGE_TRY(status);
  DATAMUNGE_TRY(plot_titles(plot, r->model, "Count", "√Frequency"));
  if (n <= 20) {
    char values[20][32];
    datamunge_text labels[20];
    const int rounding = fegetround();
    const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
    for (size_t k = 0; k < n; ++k) {
      datamunge_text_snprintf(values[k], sizeof(values[k]), "%g", r->count[k]);
      labels[k] = datamunge_text_of(values[k]);
    }
    if (restore) (void)fesetround(rounding);
    return datamunge_plot_x_ticks(plot, r->count, n, labels, n);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_rootogram_limits(const datamunge_stats_RootogramView* rootograms, size_t count,
    double* lower, double* upper) {
  if (!rootograms || !count || !lower || !upper)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rootograms: no rootograms");
  double lo = 0, hi = 0;
  for (size_t i = 0; i < count; ++i) {
    const datamunge_stats_RootogramView* r = &rootograms[i];
    if (r->size && (!r->expected || !r->observed))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_rootogram: empty rootogram");
    for (size_t k = 0; k < r->size; ++k) {
      const double e = sqrt(r->expected[k]);
      const double b = e - sqrt(r->observed[k]);
      if (b < lo) lo = b;
      if (e > hi) hi = e;
    }
  }
  const double pad = 0.05 * (hi - lo);
  *lower = lo - pad;
  *upper = hi + pad;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_glm_probability_axis(datamunge_cvec_f64 observed, bool padded, size_t count,
    double* out) {
  if (!observed.size || !observed.data || !count || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "probability plot: need observed values and a grid");
  double low = datamunge_cvec_f64_get(observed, 0), high = low;
  for (size_t i = 1; i < observed.size; ++i) {
    const double v = datamunge_cvec_f64_get(observed, i);
    if (v < low) low = v;
    if (v > high) high = v;
  }
  if (padded) {
    const double range = high - low;
    const double pad = .05 * (range < 1e-9 ? 1e-9 : range);
    low -= pad;
    high += pad;
  }
  datamunge_stats_detail_linspace(low, high, count, out);
  return DATAMUNGE_OK;
}

/** @brief Accumulates and averages predictions for each fixed reference-grid setting. */
static datamunge_status probability_by_setting(const datamunge_stats_GLMPredictionRows* pred, size_t n,
    double* mean, double* count, double* lower, double* upper) {
  if (!pred || !pred->setting || !pred->mean || (lower && (!pred->lower || !pred->upper)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "probability plot: missing predictions");
  for (size_t i = 0; i < pred->count; ++i) {
    const size_t g = pred->setting[i];
    if (g >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "probability plot: invalid prediction setting");
    mean[g] += pred->mean[i];
    count[g] += 1;
    if (lower) {
      lower[g] += pred->lower[i];
      upper[g] += pred->upper[i];
    }
  }
  for (size_t g = 0; g < n; ++g) {
    if (!count[g]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "probability plot: grid setting has no predictions");
    mean[g] /= count[g];
    if (lower) {
      lower[g] /= count[g];
      upper[g] /= count[g];
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Draws means of predictors and observed responses over up to ten equal-size bins. */
static datamunge_status observed_proportions(datamunge_plot_PlotBuilder* plot, const datamunge_stats_GLMObservedPoints* s) {
  Ranked* order = allocate(s->count, 2 * sizeof(*order));
  if (!order) return no_memory();
  for (size_t i = 0; i < s->count; ++i) order[i] = (Ranked){i, s->x[i]};
  sort_ranked(order, order + s->count, s->count);
  const size_t requested = s->count / 8;
  const size_t bins = requested < 2 ? 2 : requested > 10 ? 10 : requested;
  double x[10], y[10];
  size_t n = 0;
  for (size_t g = 0; g < bins; ++g) {
    const size_t a = g * s->count / bins, b = (g + 1) * s->count / bins;
    if (a == b) continue;
    double sx = 0, sy = 0;
    for (size_t k = a; k < b; ++k) {
      sx += order[k].value;
      sy += s->response[order[k].index];
    }
    x[n] = sx / (double)(b - a);
    y[n++] = sy / (double)(b - a);
  }
  datamunge_free(order);
  return points(plot, x, y, n, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_RED, 7);
}

datamunge_status datamunge_stats_plot_logistic_curve(datamunge_plot_PlotBuilder* plot, const double* axis,
    size_t n, const datamunge_stats_GLMPredictionRows* predicted, const datamunge_stats_GLMObservedPoints* observed,
    double level, datamunge_text x_label) {
  if (!axis || !n || !observed || !observed->count || !observed->x || !observed->response)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "probability plot: need observed values and a grid");
  double* mean = datamunge_calloc(n, 4 * sizeof(double));
  if (!mean) return no_memory();
  double* lower = mean + 2 * n;
  double* upper = lower + n;
  datamunge_status status = probability_by_setting(predicted, n, mean, mean + n, lower, upper);
  const datamunge_plot_RGB blue = DATAMUNGE_STATS_PLOT_BLUE;
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_ribbon(plot, axis, n, lower, n, upper, n, (datamunge_plot_RGB){37, 99, 235, .18});
  if (status == DATAMUNGE_OK) status = line(plot, axis, mean, n, blue, 2.5);
  datamunge_free(mean);
  DATAMUNGE_TRY(status);
  DATAMUNGE_TRY(points(plot, observed->x, observed->response, observed->count, (datamunge_plot_RGB){17, 24, 39, .35}, 4));
  DATAMUNGE_TRY(observed_proportions(plot, observed));
  const datamunge_text labels[] = {datamunge_text_of("fitted probability"), datamunge_text_of("observed"),
                                  datamunge_text_of("binned proportion")};
  const datamunge_plot_RGB colors[] = {blue, {17, 24, 39, .5}, DATAMUNGE_STATS_PLOT_RED};
  DATAMUNGE_TRY(datamunge_plot_legend(plot, labels, 3, colors, 3));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot), -.04, 1.04));
  char subtitle[128];
  const double percent = 100 * level;
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "%.0f%% confidence band; other predictors at their means", percent);
  if (restore) (void)fesetround(rounding);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Fitted probability")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x_label));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Probability"));
}

/** @brief Draws outlined observations colored by their response class. */
static datamunge_status binary_points(datamunge_plot_PlotBuilder* plot, const datamunge_stats_GLMObservedPoints* s) {
  if (!s->count) return DATAMUNGE_OK;
  double* x = allocate(s->count, 2 * sizeof(double));
  if (!x) return no_memory();
  double* y = x + s->count;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t k = 0; k < 2 && status == DATAMUNGE_OK; ++k) {
    size_t n = 0;
    for (size_t i = 0; i < s->count; ++i)
      if ((size_t)(s->response[i] >= .5) == k) {
        x[n] = s->x[i];
        y[n++] = s->y[i];
      }
    status = points(plot, x, y, n, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 7);
    if (status == DATAMUNGE_OK) status = points(plot, x, y, n, datamunge_plot_class_color(k), 5);
  }
  datamunge_free(x);
  return status;
}

/** @brief Draws filled bands and the 0.5 contour without physically transposing values. */
static datamunge_status probability_contours(datamunge_plot_PlotBuilder* plot, const double* x, size_t nx,
    const double* y, size_t ny, const double* mean, datamunge_cvec_f64* rows) {
  const double levels[] = {0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1};
  datamunge_plot_FilledContourOptions options = datamunge_plot_FilledContourOptions_default();
  options.levels = levels;
  options.n_levels = sizeof(levels) / sizeof(*levels);
  options.has_scale = true;
  options.draw_lines = false;
  options.color_bar = true;
  options.color_bar_label = datamunge_text_of("P(y = 1)");
  datamunge_plot_RGB palette[DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE];
  DATAMUNGE_TRY(datamunge_plot_diverging_colors(DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE, palette));
  DATAMUNGE_TRY(datamunge_plot_ColorScale_diverging(0, 1, .5, palette, DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE,
      &options.scale));
  for (size_t i = 0; i < nx; ++i) rows[i] = datamunge_cvec_f64_of(mean + i * ny, ny);
  DATAMUNGE_TRY(datamunge_plot_add_filled_contours(plot, x, nx, y, ny, rows, nx, &options));
  for (size_t j = 0; j < ny; ++j) rows[j] = (datamunge_cvec_f64){mean + j, nx, (ptrdiff_t)ny};
  return datamunge_plot_contour(plot, x, nx, y, ny, rows, ny, .5, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 2);
}

datamunge_status datamunge_stats_plot_logistic_surface(datamunge_plot_PlotBuilder* plot,
    const double* x, size_t nx, const double* y, size_t ny, const datamunge_stats_GLMPredictionRows* predicted,
    const datamunge_stats_GLMObservedPoints* observed, datamunge_text x_label, datamunge_text y_label) {
  if (!x || !y || nx < 2 || ny < 2 || !observed ||
      (observed->count && (!observed->x || !observed->y || !observed->response)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "probability plot: need observed values and a grid");
  if (nx > SIZE_MAX / ny || ny > PTRDIFF_MAX) return no_memory();
  const size_t n = nx * ny;
  double* mean = datamunge_calloc(n, 2 * sizeof(double));
  datamunge_cvec_f64* rows = allocate(nx > ny ? nx : ny, sizeof(*rows));
  datamunge_status status;
  if (mean && rows) {
    status = probability_by_setting(predicted, n, mean, mean + n, NULL, NULL);
    if (status == DATAMUNGE_OK) status = probability_contours(plot, x, nx, y, ny, mean, rows);
  } else {
    status = no_memory();
  }
  datamunge_free(mean);
  datamunge_free(rows);
  DATAMUNGE_TRY(status);
  DATAMUNGE_TRY(binary_points(plot, observed));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE,
      datamunge_text_of("black line: P = 0.5; points: observed y = 0 (blue) and y = 1 (red)")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Fitted probability surface")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x_label));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, y_label);
}

/** @brief Axis position and original value to format on a log scale. */
typedef struct LogTick {
  double position; /**< Log10 axis position. */
  double value;    /**< Value before the logarithm. */
} LogTick;

/** @brief Finds ticks at multiples of decades within the requested log range. */
static size_t log_ticks(double low, double high, int first, int last, const double* multiples, size_t n,
    LogTick* ticks) {
  size_t count = 0;
  for (int e = first; e <= last; ++e) {
    for (size_t i = 0; i < n; ++i) {
      const double value = multiples[i] * pow(10.0, e);
      const double position = log10(value);
      if (position >= low - 1e-9 && position <= high + 1e-9)
        ticks[count++] = (LogTick){position, value};
    }
  }
  return count;
}

/** @brief Labels a log axis, first trying 1, 2 and 5 multiples in every decade. */
static datamunge_status set_log_ticks(datamunge_plot_PlotBuilder* plot, bool x_axis, double low, double high,
    double scale) {
  if (!isfinite(low) || !isfinite(high) || high < low ||
      low < INT_MIN + 2.0 || high > INT_MAX - 2.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "log axis: invalid range");
  const int first = (int)floor(low) - 1, last = (int)ceil(high) + 1;
  const size_t decades = (size_t)((int64_t)last - first + 1);
  LogTick* ticks = allocate(decades, 9 * sizeof(*ticks));
  if (!ticks) return no_memory();
  const double standard[] = {1, 2, 5}, dense[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  size_t n = log_ticks(low, high, first, last, standard, 3, ticks);
  bool exponent = false;
  if (n > 9) {
    n = log_ticks(low, high, first, last, standard, 1, ticks);
    if (n > 9) {
      const size_t step = (n + 6) / 7;
      size_t retained = 0;
      for (size_t i = 0; i < n; i += step) ticks[retained++] = ticks[i];
      n = retained;
      exponent = true;
    }
  }
  if (n < 3) n = log_ticks(low, high, first, last, dense, 9, ticks);
  const bool fallback = n < 3;
  double* pretty = NULL;
  datamunge_status status = DATAMUNGE_OK;
  if (fallback) status = datamunge_plot_pretty_ticks(low, high, 4, &pretty, &n);
  if (status != DATAMUNGE_OK) {
    datamunge_free(ticks);
    return status;
  }
  double* positions = allocate(n, sizeof(*positions));
  datamunge_text* labels = allocate(n, sizeof(*labels));
  char (*text)[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE] = allocate(n, sizeof(*text));
  if (!positions || !labels || !text) {
    status = no_memory();
    goto done;
  }
  const int rounding = fegetround();
  const bool restore = !fallback && rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  for (size_t i = 0; i < n; ++i) {
    if (fallback) {
      positions[i] = pretty[i] * scale;
      datamunge_plot_format_value(pow(10.0, pretty[i]), 2, text[i], sizeof(text[i]));
    } else {
      if (exponent) datamunge_text_snprintf(text[i], sizeof(text[i]), "1e%.0f", ticks[i].position);
      else datamunge_text_snprintf(text[i], sizeof(text[i]), "%g", ticks[i].value);
    }
    labels[i] = datamunge_text_of(text[i]);
  }
  if (restore) (void)fesetround(rounding);
  if (!fallback)
    for (size_t i = 0; i < n; ++i) positions[i] = ticks[i].position * scale;
  status = x_axis ? datamunge_plot_x_ticks(plot, positions, n, labels, n)
                  : datamunge_plot_y_ticks(plot, positions, n, labels, n);
done:
  datamunge_free(pretty);
  datamunge_free(ticks);
  datamunge_free(positions);
  datamunge_free(labels);
  datamunge_free(text);
  return status;
}

datamunge_status datamunge_stats_plot_odds_ratios(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_CoefficientSetView* models, size_t count, datamunge_text x_label) {
  if (!count) return datamunge_stats_plot_coefficients(plot, models, count);
  if (!models) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_odds_ratios: missing model sets");
  const double ln10 = 2.3025850929940456840179914546843642, cap = 10 * ln10;
  size_t terms_count = 0;
  for (size_t i = 0; i < count; ++i) {
    if (models[i].count && !models[i].terms)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_odds_ratios: missing model coefficients");
    if (models[i].count > SIZE_MAX - terms_count) return no_memory();
    terms_count += models[i].count;
  }
  datamunge_stats_CoefficientSetView* sets = allocate(count, sizeof(*sets));
  datamunge_stats_CoefficientEstimateView* terms = allocate(terms_count, sizeof(*terms));
  if (!sets || !terms) {
    datamunge_free(sets);
    datamunge_free(terms);
    return no_memory();
  }
  bool cut = false;
  double lo = 0, hi = 0;
  for (size_t i = 0, pos = 0; i < count; ++i) {
    sets[i] = (datamunge_stats_CoefficientSetView){models[i].model, terms + pos, models[i].count};
    for (size_t j = 0; j < models[i].count; ++j, ++pos) {
      terms[pos] = models[i].terms[j];
      double* values[] = {&terms[pos].lower, &terms[pos].upper, &terms[pos].estimate};
      for (size_t q = 0; q < 3; ++q) {
        double v = *values[q];
        if (!(fabs(v) <= cap)) {
          v = clip(v, -cap, cap);
          *values[q] = v;
          cut = true;
        }
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }
  }
  const datamunge_status status = datamunge_stats_plot_coefficients(plot, sets, count);
  datamunge_free(terms);
  datamunge_free(sets);
  DATAMUNGE_TRY(status);
  const double span = hi - lo, pad = .06 * (span < .1 ? .1 : span);
  lo -= pad;
  hi += pad;
  DATAMUNGE_TRY(set_log_ticks(plot, true, lo / ln10, hi / ln10, ln10));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(plot), lo, hi));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Odds ratios")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x_label));
  if (cut)
    DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE,
        datamunge_text_of("values beyond 1e-10 or 1e10 are cut at the axis edge")));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_glm_wald_terms(const datamunge_text* names, datamunge_cvec_f64 beta,
    datamunge_cmat_f64 covariance, double level, datamunge_stats_CoefficientEstimateView* out) {
  if (covariance.rows != beta.size || covariance.cols < beta.size || (beta.size && !covariance.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "coefficient_set: the conditional fit has no covariance");
  if (!(level > 0 && level < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "coefficient_set: level must be in (0, 1)");
  if (beta.size && (!names || !beta.data || !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "coefficient_set: missing estimates or output");
  double z;
  DATAMUNGE_TRY(normal_quantile(.5 + level / 2, &z));
  for (size_t j = 0; j < beta.size; ++j) {
    const double se = sqrt(datamunge_cmat_f64_get(covariance, j, j));
    const double estimate = datamunge_cvec_f64_get(beta, j);
    out[j] = (datamunge_stats_CoefficientEstimateView){names[j], estimate, estimate - z * se, estimate + z * se};
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_mean_variance(datamunge_cvec_f64 observed, datamunge_cvec_f64 fitted,
    size_t groups, double* mean, double* variance, size_t* size) {
  const size_t n = fitted.size;
  if (observed.size != n || !valid_view(observed) || !valid_view(fitted))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mean_variance: sizes differ");
  if (!groups || n < groups)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mean_variance: fewer observations than groups");
  if (!mean || !variance || !size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mean_variance: missing output");
  Ranked* ordered = allocate(n, 2 * sizeof(*ordered));
  if (!ordered) return no_memory();
  for (size_t i = 0; i < n; ++i) ordered[i] = (Ranked){i, datamunge_cvec_f64_get(fitted, i)};
  sort_ranked(ordered, ordered + n, n);
  const size_t each = n / groups, extra = n % groups;
  for (size_t g = 0, lo = 0, rem = 0; g < groups; ++g) {
    const bool carry = rem >= groups - extra;
    const size_t hi = lo + each + carry;
    rem = carry ? rem - (groups - extra) : rem + extra;
    double sm = 0, sv = 0;
    for (size_t j = lo; j < hi; ++j) {
      const double f = ordered[j].value;
      const double d = datamunge_cvec_f64_get(observed, ordered[j].index) - f;
      sm += f;
      sv += d * d;
    }
    size[g] = hi - lo;
    mean[g] = sm / (double)size[g];
    variance[g] = sv / (double)size[g];
    lo = hi;
  }
  datamunge_free(ordered);
  return DATAMUNGE_OK;
}

/** @brief Samples a curve on the log-mean grid and returns its positive values and axis extent. */
static datamunge_status draw_variance_curve(datamunge_plot_PlotBuilder* plot, const datamunge_stats_VarianceCurveView* curve,
    const double* grid, size_t grid_count, datamunge_plot_RGB color, double* low, double* high, bool* drawn) {
  double x[80], y[80];
  size_t n = 0;
  for (size_t j = 0; j < grid_count; ++j) {
    double value;
    DATAMUNGE_TRY(curve->evaluate(curve->context, pow(10.0, grid[j]), &value));
    if (value > 0 && isfinite(value)) {
      x[n] = grid[j];
      y[n] = log10(value);
      if (y[n] < *low) *low = y[n];
      if (y[n] > *high) *high = y[n];
      ++n;
    }
  }
  *drawn = n != 0;
  return n ? line(plot, x, y, n, color, 2.2) : DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_mean_variance(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 means,
    datamunge_cvec_f64 variances, const datamunge_stats_VarianceCurveView* curves, size_t curve_count) {
  if (means.size != variances.size || !valid_view(means) || !valid_view(variances) || (curve_count && !curves))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_mean_variance: invalid mean, variance or curve data");
  if (curve_count == SIZE_MAX) return no_memory();
  double* x = allocate(means.size, 2 * sizeof(double));
  datamunge_text* labels = allocate(curve_count + 1, sizeof(*labels));
  datamunge_plot_RGB* colors = allocate(curve_count + 1, sizeof(*colors));
  datamunge_status status = DATAMUNGE_OK;
  if (!x || !labels || !colors) {
    status = no_memory();
    goto done;
  }
  double* y = x + means.size;
  double x0 = INFINITY, x1 = -INFINITY, y0 = INFINITY, y1 = -INFINITY;
  size_t n = 0;
  for (size_t j = 0; j < means.size; ++j) {
    const double m = datamunge_cvec_f64_get(means, j), v = datamunge_cvec_f64_get(variances, j);
    if (m > 0 && v > 0) {
      x[n] = log10(m);
      y[n] = log10(v);
      if (x[n] < x0) x0 = x[n];
      if (x[n] > x1) x1 = x[n];
      if (y[n] < y0) y0 = y[n];
      if (y[n] > y1) y1 = y[n];
      ++n;
    }
  }
  if (!n) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_mean_variance: no group has a positive mean and variance");
    goto done;
  }
  if (x1 - x0 < .2) {
    x0 -= .1;
    x1 += .1;
  }
  double grid[80];
  datamunge_stats_detail_linspace(x0, x1, 80, grid);
  size_t legend_count = 0;
  for (size_t i = 0; i < curve_count; ++i) {
    if (!curves[i].evaluate) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_mean_variance: missing curve callback");
      goto done;
    }
    bool drawn;
    const datamunge_plot_RGB color = datamunge_plot_class_color(i + 1);
    status = draw_variance_curve(plot, &curves[i], grid, 80, color, &y0, &y1, &drawn);
    if (status != DATAMUNGE_OK) goto done;
    if (drawn) {
      labels[legend_count] = curves[i].label;
      colors[legend_count++] = color;
    }
  }
  const datamunge_plot_RGB ink = DATAMUNGE_STATS_PLOT_INK;
  status = points(plot, x, y, n, ink, 6);
  if (status != DATAMUNGE_OK) goto done;
  labels[legend_count] = datamunge_text_of("grouped data");
  colors[legend_count++] = ink;
  status = datamunge_plot_legend(plot, labels, legend_count, colors, legend_count);
  if (status != DATAMUNGE_OK) goto done;
  const double span = y1 - y0, pad = .05 * (span < .2 ? .2 : span);
  status = set_log_ticks(plot, true, x0, x1, 1);
  if (status == DATAMUNGE_OK) status = set_log_ticks(plot, false, y0 - pad, y1 + pad, 1);
  if (status == DATAMUNGE_OK) status = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot), y0 - pad, y1 + pad);
  if (status == DATAMUNGE_OK)
    status = plot_titles(plot, datamunge_text_of("Mean–variance relationship"), "Mean (log scale)", "Variance (log scale)");
  if (status == DATAMUNGE_OK) {
    char subtitle[80];
    datamunge_text_snprintf(subtitle, sizeof(subtitle), "%zu groups of similar fitted mean", means.size);
    status = datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle));
  }
done:
  datamunge_free(x);
  datamunge_free(labels);
  datamunge_free(colors);
  return status;
}

/** @brief Builds one path and tracks the common coefficient axis bounds. */
static datamunge_status plot_iteration_path(datamunge_plot_PlotBuilder* plot, const double* x, size_t n,
    datamunge_cvec_f64 coefficient, datamunge_plot_RGB color, double* scratch, double* low, double* high) {
  for (size_t i = 0; i < n; ++i) {
    const double b = datamunge_cvec_f64_get(coefficient, i);
    if (b < *low) *low = b;
    if (b > *high) *high = b;
    scratch[i] = b;
  }
  DATAMUNGE_TRY(line(plot, x, scratch, n, color, 2.2));
  return points(plot, x, scratch, n, color, 4.5);
}

datamunge_status datamunge_stats_plot_glm_iterations(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 iterations, const datamunge_cvec_f64* coefficients, const datamunge_text* names, size_t count,
    datamunge_cvec_f64 reference, datamunge_text reference_label, size_t fit_iterations, bool converged, bool boundary) {
  if ((reference.size && reference.size != count) || !valid_view(reference))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_coefficient_iterations: one reference value per coefficient");
  if (!iterations.size || !iterations.data || !count || !names || !coefficients)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_coefficient_iterations: missing iteration history");
  if (count == SIZE_MAX) return no_memory();
  const size_t total = count + (reference.size != 0);
  datamunge_text* labels = allocate(total, sizeof(*labels));
  datamunge_plot_RGB* colors = allocate(total, sizeof(*colors));
  double* x = allocate(iterations.size, 2 * sizeof(double));
  datamunge_text_buffer legend = {0};
  datamunge_status status = DATAMUNGE_OK;
  if (!labels || !colors || !x) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < iterations.size; ++i) x[i] = datamunge_cvec_f64_get(iterations, i);
  double low = 0, high = 0;
  for (size_t i = 0; i < reference.size; ++i) {
    const double value = datamunge_cvec_f64_get(reference, i);
    if (value < low) low = value;
    if (value > high) high = value;
  }
  for (size_t j = 0; j < count; ++j) {
    if (!coefficients[j].data || coefficients[j].size != iterations.size) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_coefficient_iterations: invalid coefficient history");
      goto done;
    }
    labels[j] = names[j];
    const datamunge_plot_RGB color = datamunge_plot_class_color(j);
    colors[j] = color;
    status = plot_iteration_path(plot, x, iterations.size, coefficients[j], color, x + iterations.size, &low, &high);
    if (status != DATAMUNGE_OK) goto done;
    if (reference.size) {
      const datamunge_plot_RGB faded = {color.r, color.g, color.b, .55};
      status = datamunge_plot_abline(plot, datamunge_cvec_f64_get(reference, j), 0, faded, 1.2);
      if (status != DATAMUNGE_OK) goto done;
    }
  }
  if (reference.size) {
    datamunge_text_append(&legend, reference_label);
    datamunge_text_append(&legend, datamunge_text_of(" (thin lines)"));
    if (legend.failed) {
      status = no_memory();
      goto done;
    }
    labels[count] = datamunge_text_n(legend.data, legend.size);
    colors[count] = (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_LIGHT;
  }
  status = datamunge_plot_legend(plot, labels, total, colors, total);
  if (status != DATAMUNGE_OK) goto done;
  const double range = high - low, span = range < 1e-9 ? 1e-9 : range;
  status = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot), low - .05 * span,
      high + (.12 + .08 * (double)total) * span);
  if (status == DATAMUNGE_OK)
    status = plot_titles(plot, datamunge_text_of("Coefficients by iteration"), "IRLS iteration", "Coefficient");
  if (status == DATAMUNGE_OK) {
    char subtitle[100];
    datamunge_text_snprintf(subtitle, sizeof(subtitle), "%zu iterations; converged: %s; boundary: %s", fit_iterations,
        converged ? "yes" : "no", boundary ? "yes" : "no");
    status = datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle));
  }
done:
  datamunge_free(x);
  datamunge_free(labels);
  datamunge_free(colors);
  datamunge_text_buffer_free(&legend);
  return status;
}

datamunge_status datamunge_stats_glm_column_means(datamunge_cmat_f64 design, double* out) {
  if ((design.cols && !out) || (design.rows && design.cols && !design.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "column means: missing design or output");
  for (size_t j = 0; j < design.cols; ++j) out[j] = 0;
  for (size_t i = 0; i < design.rows; ++i)
    for (size_t j = 0; j < design.cols; ++j) out[j] += datamunge_cmat_f64_get(design, i, j);
  const double denominator = design.rows ? (double)design.rows : 1;
  for (size_t j = 0; j < design.cols; ++j) out[j] /= denominator;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_glm_sweep_design(datamunge_cmat_f64 design, size_t column, datamunge_mat_f64 sweep,
    double* values) {
  if (!design.rows || column >= design.cols || sweep.rows < 2 || sweep.cols != design.cols ||
      !design.data || !sweep.data || !values)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sweep_design: empty design, column out of range or fewer than two points");
  double low = datamunge_cmat_f64_get(design, 0, column), high = low;
  for (size_t i = 1; i < design.rows; ++i) {
    const double value = datamunge_cmat_f64_get(design, i, column);
    if (value < low) low = value;
    if (value > high) high = value;
  }
  datamunge_stats_detail_linspace(low, high, sweep.rows, values);
  for (size_t j = 0; j < design.cols; ++j) {
    double total = 0;
    if (j != column)
      for (size_t i = 0; i < design.rows; ++i) total += datamunge_cmat_f64_get(design, i, j);
    const double mean = total / (double)design.rows;
    for (size_t i = 0; i < sweep.rows; ++i)
      *datamunge_mat_f64_at(sweep, i, j) = j == column ? values[i] : mean;
  }
  return DATAMUNGE_OK;
}

/** @brief Applies a title, borrowed axis captions and unit probability limits to a panel. */
static datamunge_status probability_titles(datamunge_plot_PlotBuilder* p, const char* title, datamunge_text x_label) {
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, 1));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, x_label));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Probability"));
}

datamunge_status datamunge_stats_plot_class_probabilities(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 x,
    datamunge_cmat_f64 probabilities, const datamunge_text* classes, size_t count, bool stacked,
    datamunge_text x_label) {
  const size_t n = x.size;
  if (!n || !x.data || probabilities.rows != n || probabilities.cols != count ||
      (count && (!classes || !probabilities.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_class_probabilities: shapes do not match");
  datamunge_plot_RGB* colors = allocate(count, sizeof(*colors));
  double* values = datamunge_calloc(n, (stacked ? 3 : 2) * sizeof(double));
  datamunge_status status = DATAMUNGE_OK;
  if (!colors || !values) {
    status = no_memory();
    goto done;
  }
  double* column = values + n;
  double* below = column + n;
  for (size_t i = 0; i < n; ++i) values[i] = datamunge_cvec_f64_get(x, i);
  for (size_t c = 0; c < count; ++c) {
    colors[c] = datamunge_plot_class_color(c);
    if (stacked) {
      for (size_t i = 0; i < n; ++i) column[i] = below[i] + datamunge_cmat_f64_get(probabilities, i, c);
      datamunge_plot_RGB fill = colors[c];
      fill.alpha = .75;
      status = datamunge_plot_ribbon(plot, values, n, below, n, column, n, fill);
      memcpy(below, column, n * sizeof(*below));
    } else {
      for (size_t i = 0; i < n; ++i) column[i] = datamunge_cmat_f64_get(probabilities, i, c);
      status = line(plot, values, column, n, colors[c], 2.5);
    }
    if (status != DATAMUNGE_OK) goto done;
  }
  status = datamunge_plot_legend(plot, classes, count, colors, count);
  if (status == DATAMUNGE_OK)
    status = probability_titles(plot, stacked ? "Class probabilities (stacked)" : "Class probabilities", x_label);
done:
  datamunge_free(colors);
  datamunge_free(values);
  return status;
}

/** @brief Draws cumulative probabilities and cut-point markers in category order. */
static datamunge_status ordinal_cumulative(datamunge_plot_PlotBuilder* plot, const double* x, size_t n,
    const double* probabilities, const datamunge_stats_OrdinalPlotFit* fit, double other, double beta,
    const datamunge_text* names, size_t count, datamunge_text x_label) {
  const size_t q = count - 1;
  double* values = datamunge_calloc(n, sizeof(*values));
  datamunge_plot_RGB* colors = allocate(q, sizeof(*colors));
  datamunge_text* labels = allocate(q, sizeof(*labels));
  datamunge_text_buffer* text = datamunge_calloc(q, sizeof(*text));
  datamunge_status status = DATAMUNGE_OK;
  if (!values || !colors || !labels || !text) {
    status = no_memory();
    goto done;
  }
  for (size_t k = 0; k < q; ++k) {
    for (size_t i = 0; i < n; ++i) values[i] += probabilities[i * count + k];
    colors[k] = datamunge_plot_class_color(k);
    status = line(plot, x, values, n, colors[k], 2.5);
    if (status != DATAMUNGE_OK) goto done;
    if (beta != 0) {
      const double at = (fit->cutpoints.data[k] - other) / beta;
      if (at >= x[0] && at <= x[n - 1]) {
        datamunge_plot_RGB marker = colors[k];
        marker.alpha = .6;
        status = datamunge_plot_abline_v(plot, at, marker, 1.2);
        if (status != DATAMUNGE_OK) goto done;
      }
    }
    datamunge_text_append(&text[k], datamunge_text_of("P(Y ≤ "));
    datamunge_text_append(&text[k], names[k]);
    datamunge_text_append(&text[k], datamunge_text_of(")"));
    if (text[k].failed) {
      status = no_memory();
      goto done;
    }
    labels[k] = datamunge_text_n(text[k].data, text[k].size);
  }
  status = datamunge_plot_abline(plot, .5, 0, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_LIGHT, 1);
  if (status == DATAMUNGE_OK) status = datamunge_plot_legend(plot, labels, q, colors, q);
  if (status == DATAMUNGE_OK) status = probability_titles(plot, "Cumulative probabilities", x_label);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of("vertical lines: cut-points"));
done:
  if (text) {
    for (size_t k = 0; k < q; ++k) datamunge_text_buffer_free(&text[k]);
    datamunge_free(text);
  }
  datamunge_free(labels);
  datamunge_free(colors);
  datamunge_free(values);
  return status;
}

datamunge_status datamunge_stats_plot_ordinal_probabilities(datamunge_plot_PlotBuilder* cumulative,
    datamunge_plot_PlotBuilder* categories, datamunge_cmat_f64 design, size_t column,
    const datamunge_stats_OrdinalPlotFit* fit, const datamunge_text* labels, size_t count, datamunge_text x_label) {
  if (!fit || !count || !labels || count - 1 != fit->cutpoints.size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_ordinal_probabilities: one level name per category");
  if (column >= design.cols || fit->coefficients.size != design.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "plot_ordinal_probabilities: column out of range or design does not match the fit");
  if (fit->level_count != count || count < 2 || !fit->cutpoints.data || !fit->coefficients.data ||
      fit->cutpoints.stride != 1 || fit->coefficients.stride != 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ordinal_regression: invalid prediction design or fitted parameters");
  enum { points_count = 121 };
  double x[points_count];
  double* query = allocate(design.cols, points_count * sizeof(double));
  double* prob = allocate(count, points_count * sizeof(double));
  datamunge_status status = DATAMUNGE_OK;
  if (!query || !prob) {
    status = no_memory();
    goto done;
  }
  const datamunge_mat_f64 sweep = datamunge_mat_f64_of(query, points_count, design.cols);
  status = datamunge_stats_glm_sweep_design(design, column, sweep, x);
  if (status != DATAMUNGE_OK) goto done;
  status = datamunge_stats_ordinal_regression_predict(fit->cutpoints.data, count - 1, count, fit->coefficients.data,
      fit->coefficients.size, datamunge_mat_f64_const(sweep), prob);
  if (status != DATAMUNGE_OK) goto done;
  double other = 0;
  for (size_t j = 0; j < design.cols; ++j)
    if (j != column) other += query[j] * fit->coefficients.data[j];
  status = ordinal_cumulative(cumulative, x, points_count, prob, fit, other, fit->coefficients.data[column], labels,
      count, x_label);
  if (status == DATAMUNGE_OK)
    status = datamunge_stats_plot_class_probabilities(categories, datamunge_cvec_f64_of(x, points_count),
        datamunge_cmat_f64_of(prob, points_count, count), labels, count, false, x_label);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_set_text(categories, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Category probabilities"));
done:
  datamunge_free(query);
  datamunge_free(prob);
  return status;
}

/** @brief Predicts class indices for a matrix of points in one slice row. */
typedef datamunge_status (*SlicePredict)(void* model, datamunge_cmat_f64 query, size_t* out);

/** @brief Holds reusable native query rows for one two-dimensional classification slice. */
typedef struct ProbabilitySlice {
  const datamunge_stats_GLMRegionView* region; /**< Predictor columns and plot settings. */
  SlicePredict predict;                       /**< Native class prediction. */
  void* model;                               /**< Borrowed model and prediction scratch. */
  const double* means;                        /**< Predictor means outside the plotted axes. */
  double* query;                              /**< One row-major predictor row per grid cell. */
} ProbabilitySlice;

/** @brief Predicts one complete raster row with common nuisance predictors. */
static datamunge_status classify_slice(void* context, const double* x, size_t n, double y, size_t* out,
    size_t* done) {
  ProbabilitySlice* slice = context;
  const size_t p = slice->region->design.cols;
  for (size_t i = 0; i < n; ++i) {
    double* row = slice->query + i * p;
    memcpy(row, slice->means, p * sizeof(*row));
    row[slice->region->x_column] = x[i];
    row[slice->region->y_column] = y;
  }
  *done = 0;
  const datamunge_status status = slice->predict(slice->model, datamunge_cmat_f64_of(slice->query, n, p), out);
  if (status == DATAMUNGE_OK) *done = n;
  return status;
}

/** @brief Finds two predictor limits, expanding a constant column by the same minimum width. */
static void region_limits(datamunge_cmat_f64 design, size_t column, double bounds[2]) {
  double low = datamunge_cmat_f64_get(design, 0, column), high = low;
  for (size_t i = 1; i < design.rows; ++i) {
    const double value = datamunge_cmat_f64_get(design, i, column);
    if (value < low) low = value;
    if (value > high) high = value;
  }
  const double width = high - low;
  const double pad = .05 * (width < 1e-9 ? 1e-9 : width);
  bounds[0] = low - pad;
  bounds[1] = high + pad;
}

/** @brief Checks observed predictors and the two distinct plotted columns. */
static bool valid_region(const datamunge_stats_GLMRegionView* r) {
  return r && r->design.rows && r->design.data && r->x_column < r->design.cols &&
      r->y_column < r->design.cols && r->x_column != r->y_column;
}

/** @brief Shades a fitted slice using the same tinted palette and box for both model types. */
static datamunge_status shade_region(datamunge_plot_PlotBuilder* plot, const datamunge_stats_GLMRegionView* r,
    size_t resolution, size_t count, SlicePredict predict, void* context, double box[4]) {
  const size_t p = r->design.cols;
  if (resolution == SIZE_MAX || p > SIZE_MAX / (resolution + 1)) return no_memory();
  double* means = allocate((resolution + 1) * p, sizeof(*means));
  datamunge_plot_RGB* fills = allocate(count, sizeof(*fills));
  if (!means || !fills) {
    datamunge_free(means);
    datamunge_free(fills);
    return no_memory();
  }
  for (size_t k = 0; k < count; ++k) fills[k] = datamunge_plot_tint(datamunge_plot_class_color(k), .75);
  region_limits(r->design, r->x_column, box);
  region_limits(r->design, r->y_column, box + 2);
  datamunge_status status = datamunge_stats_glm_column_means(r->design, means);
  if (status == DATAMUNGE_OK) {
    ProbabilitySlice slice = {r, predict, context, means, means + p};
    status = datamunge_plot_add_class_regions(plot, classify_slice, &slice, box[0], box[1], box[2], box[3],
                                            resolution, fills, count);
  }
  datamunge_free(means);
  datamunge_free(fills);
  return status;
}

/** @brief Draws observed classes in fitted palette order, with outlines and a legend. */
static datamunge_status plot_region_samples(datamunge_plot_PlotBuilder* plot, const datamunge_stats_GLMRegionView* r,
    const size_t* labels, const datamunge_text* names, size_t count) {
  double* x = allocate(r->design.rows, 2 * sizeof(double));
  datamunge_plot_RGB* colors = allocate(count, sizeof(*colors));
  if (!x || !colors) {
    datamunge_free(x);
    datamunge_free(colors);
    return no_memory();
  }
  double* y = x + r->design.rows;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t c = 0; c < count && status == DATAMUNGE_OK; ++c) {
    colors[c] = datamunge_plot_class_color(c);
    size_t n = 0;
    for (size_t i = 0; i < r->design.rows; ++i) {
      if (labels[i] != c) continue;
      x[n] = datamunge_cmat_f64_get(r->design, i, r->x_column);
      y[n++] = datamunge_cmat_f64_get(r->design, i, r->y_column);
    }
    status = points(plot, x, y, n, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 7);
    if (status == DATAMUNGE_OK) status = points(plot, x, y, n, colors[c], 5);
  }
  if (status == DATAMUNGE_OK) status = datamunge_plot_legend(plot, names, count, colors, count);
  datamunge_free(x);
  datamunge_free(colors);
  return status;
}

/** @brief Applies shared axis labels and model-specific captions to a decision map. */
static datamunge_status region_titles(datamunge_plot_PlotBuilder* plot, const datamunge_stats_GLMRegionView* region,
    const char* title, const char* subtitle) {
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, region->x_label));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, region->y_label);
}

/** @brief Fitted multinomial coefficients and reusable probability rows for a decision slice. */
typedef struct MultinomialSlice {
  const datamunge_stats_MultinomialPlotFit* fit; /**< Borrowed fit. */
  double* probabilities;                       /**< One probability row per query. */
} MultinomialSlice;

/** @brief Maps probability rows to their first maximum, matching the multinomial plot. */
static datamunge_status predict_multinomial_slice(void* context, datamunge_cmat_f64 query, size_t* out) {
  const MultinomialSlice* slice = context;
  const datamunge_stats_MultinomialPlotFit* fit = slice->fit;
  const size_t count = fit->class_count;
  DATAMUNGE_TRY(datamunge_stats_multinomial_logistic_predict(fit->classes, count, fit->baseline, fit->coefficients,
      query, slice->probabilities));
  for (size_t i = 0; i < query.rows; ++i) {
    const double* row = slice->probabilities + i * count;
    size_t best = 0;
    for (size_t c = 1; c < count; ++c)
      if (row[c] > row[best]) best = c;
    out[i] = best;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_multinomial_regions(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_GLMRegionView* region, const datamunge_stats_MultinomialPlotFit* fit,
    const size_t* labels, size_t n_labels, const datamunge_text* classes, size_t count) {
  if (!valid_region(region))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_multinomial_regions: columns must be distinct and in range");
  if (n_labels != region->design.rows || !labels)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_multinomial_regions: one label per row");
  if (!fit || fit->class_count < 2 || !fit->classes || (fit->coefficients.cols && !fit->coefficients.data) || (count && !classes))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multinomial_logistic: incompatible prediction design or coefficient layout");
  const size_t resolution = region->resolution < 2 ? 2 : region->resolution;
  if (resolution > SIZE_MAX / fit->class_count) return no_memory();
  double* probability = allocate(resolution * fit->class_count, sizeof(*probability));
  if (!probability) return no_memory();
  MultinomialSlice slice = {fit, probability};
  double box[4];
  const datamunge_status status = shade_region(plot, region, resolution, count, predict_multinomial_slice, &slice, box);
  datamunge_free(probability);
  DATAMUNGE_TRY(status);
  DATAMUNGE_TRY(plot_region_samples(plot, region, labels, classes, count));
  return region_titles(plot, region, "Decision regions", "other columns at their means");
}

/** @brief Fitted discriminant model and reusable posterior rows for a decision slice. */
typedef struct DiscriminantSlice {
  const datamunge_stats_RegularizedDiscriminantFit* fit; /**< Borrowed fit. */
  double* posterior;                                    /**< One posterior row per query. */
} DiscriminantSlice;

/** @brief Predicts raw class indices through the native discriminant fit. */
static datamunge_status predict_discriminant_slice(void* context, datamunge_cmat_f64 query, size_t* out) {
  const DiscriminantSlice* slice = context;
  return datamunge_stats_RegularizedDiscriminantFit_predict(slice->fit, query, out,
      datamunge_mat_f64_of(slice->posterior, query.rows, slice->fit->classes));
}

/** @brief Draws kept segments of a class ellipse, plus the outlined class mean. */
static datamunge_status plot_region_ellipse(datamunge_plot_PlotBuilder* plot, const datamunge_stats_GLMRegionView* r,
    const datamunge_stats_RegularizedDiscriminantFit* fit, size_t c, double radius, const double box[4]) {
  enum { steps = 120 };
  const size_t p = fit->p, a = r->x_column, b = r->y_column;
  const double* cov = fit->covariances + c * p * p;
  const double mx = fit->means[c * p + a], my = fit->means[c * p + b];
  const datamunge_plot_RGB color = datamunge_plot_class_color(c);
  double x[steps + 1], y[steps + 1];
  const size_t n = datamunge_stats_detail_ellipse_points(mx, my, cov[a * p + a], cov[a * p + b], cov[b * p + b],
      radius, steps, x, y);
  for (size_t i = 0, start = 0; i <= n; ++i) {
    if (i < n && x[i] >= box[0] && x[i] <= box[1] && y[i] >= box[2] && y[i] <= box[3]) continue;
    if (i - start >= 2) DATAMUNGE_TRY(line(plot, x + start, y + start, i - start, color, 1.6));
    start = i + 1;
  }
  DATAMUNGE_TRY(points(plot, &mx, &my, 1, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 13));
  return points(plot, &mx, &my, 1, color, 9);
}

/** @brief Maps textual sample labels to their indices in the fitted class list. */
static datamunge_status region_class_indices(const datamunge_text* names, size_t count, const datamunge_text* labels,
    size_t n_labels, size_t* indices) {
  for (size_t i = 0; i < n_labels; ++i) {
    const datamunge_text label = labels[i];
    size_t c = 0;
    for (; c < count; ++c)
      if (names[c].size == label.size && (!label.size || (label.data && memcmp(names[c].data, label.data, label.size) == 0)))
        break;
    if (c == count) {
      const int length = label.size <= INT_MAX ? (int)label.size : INT_MAX;
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_discriminant_regions: unknown label %.*s",
          length, label.data ? label.data : "");
    }
    indices[i] = c;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_discriminant_regions(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_GLMRegionView* region, const datamunge_stats_RegularizedDiscriminantFit* fit,
    const datamunge_text* labels, size_t n_labels) {
  if (!valid_region(region))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_discriminant_regions: columns must be distinct and in range");
  if (n_labels != region->design.rows || !labels)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_discriminant_regions: one label per row");
  if (!fit || !fit->classes || fit->p != region->design.cols || !fit->labels || !fit->label_sizes ||
      !fit->covariances || !fit->means)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "discriminant analysis: incompatible prediction rows");
  const size_t count = fit->classes, resolution = region->resolution < 2 ? 2 : region->resolution;
  if (resolution > SIZE_MAX / count) return no_memory();
  datamunge_text* classes = allocate(count, sizeof(*classes));
  size_t* indices = allocate(n_labels, sizeof(*indices));
  double* posterior = allocate(resolution * count, sizeof(*posterior));
  datamunge_status status = DATAMUNGE_OK;
  if (!classes || !indices || !posterior) {
    status = no_memory();
    goto done;
  }
  for (size_t c = 0; c < count; ++c) classes[c] = datamunge_text_n(fit->labels[c], fit->label_sizes[c]);
  status = region_class_indices(classes, count, labels, n_labels, indices);
  if (status != DATAMUNGE_OK) goto done;
  DiscriminantSlice slice = {fit, posterior};
  double box[4];
  status = shade_region(plot, region, resolution, count, predict_discriminant_slice, &slice, box);
  if (status != DATAMUNGE_OK) goto done;
  status = plot_region_samples(plot, region, indices, classes, count);
  if (status != DATAMUNGE_OK) goto done;
  double chi;
  status = datamunge_random_chi_squared_quantile(.95, 2, &chi);
  if (status != DATAMUNGE_OK) goto done;
  const double radius = sqrt(chi);
  for (size_t c = 0; c < count; ++c) {
    status = plot_region_ellipse(plot, region, fit, c, radius, box);
    if (status != DATAMUNGE_OK) goto done;
  }
  status = region_titles(plot, region, "Discriminant regions",
      fit->p > 2 ? "large markers: class means; ellipses: 95% fitted covariance; others at their means"
                 : "large markers: class means; ellipses: 95% of each fitted covariance");
done:
  datamunge_free(classes);
  datamunge_free(indices);
  datamunge_free(posterior);
  return status;
}

/** @brief Scratch reused when fitting each cut-point's binary logit. */
typedef struct SplitWorkspace {
  datamunge_cmat_f64 design;   /**< Design including the intercept in column zero. */
  datamunge_cvec_f64 weights;  /**< Optional positive case weights. */
  double* estimate;            /**< Coefficients, with intercept. */
  double* score;               /**< Scores for one Newton update. */
  double* information;         /**< Row-major information matrix. */
  double* covariance;          /**< Inverse information from the last update. */
  datamunge_cvec_f64* rows;    /**< Views of the information matrix rows. */
} SplitWorkspace;

/** @brief Fits one binary split by the diagnostic's original Newton updates. */
static datamunge_status split_logistic_fit(SplitWorkspace* w, const int64_t* labels, int64_t cut) {
  const size_t p = w->design.cols;
  memset(w->estimate, 0, p * sizeof(double));
  for (size_t it = 0; it < 60; ++it) {
    memset(w->information, 0, p * p * sizeof(double));
    memset(w->score, 0, p * sizeof(double));
    for (size_t i = 0; i < w->design.rows; ++i) {
      const double* row = w->design.data + i * p;
      double eta = 0;
      for (size_t j = 0; j < p; ++j) eta += row[j] * w->estimate[j];
      const double weight = w->weights.size ? datamunge_cvec_f64_get(w->weights, i) : 1;
      const double mu = 1.0 / (1.0 + exp(-eta)), wi = weight * mu * (1 - mu);
      const double y = labels[i] > cut ? 1.0 : 0.0;
      for (size_t j = 0; j < p; ++j) {
        w->score[j] += weight * row[j] * (y - mu);
        for (size_t k = 0; k < p; ++k) w->information[j * p + k] += wi * row[j] * row[k];
      }
    }
    DATAMUNGE_TRY(datamunge_stats_detail_inverse(w->rows, p, "threshold_slopes", w->covariance));
    double step = 0;
    for (size_t j = 0; j < p; ++j) {
      double update = 0;
      for (size_t k = 0; k < p; ++k) update += w->covariance[j * p + k] * w->score[k];
      w->estimate[j] += update;
      if (fabs(update) > step) step = fabs(update);
    }
    for (size_t j = 0; j < p; ++j)
      if (!isfinite(w->estimate[j]) || fabs(w->estimate[j]) > 50)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "threshold_slopes: a split is separated");
    if (step < 1e-10) return DATAMUNGE_OK;
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "threshold_slopes: a split did not converge (separation?)");
}

/** @brief Orders signed category labels without subtraction overflow. */
static int compare_ordinal_label(const void* a, const void* b) {
  const int64_t x = *(const int64_t*)a, y = *(const int64_t*)b;
  return (x > y) - (x < y);
}

void datamunge_stats_ThresholdSlopes_clear(datamunge_stats_ThresholdSlopes* slopes) {
  if (!slopes) return;
  datamunge_free(slopes->estimate);
  *slopes = (datamunge_stats_ThresholdSlopes){0};
}

datamunge_status datamunge_stats_threshold_slopes(datamunge_cmat_f64 design, const int64_t* labels, size_t n_labels,
    const datamunge_stats_OrdinalPlotFit* pooled, datamunge_cvec_f64 weights, double level,
    datamunge_stats_ThresholdSlopes* out) {
  const size_t n = design.rows, p = design.cols;
  if ((weights.size && weights.size != n) || !valid_view(weights))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "threshold_slopes: one weight per row");
  for (size_t i = 0; i < weights.size; ++i) {
    const double weight = datamunge_cvec_f64_get(weights, i);
    if (!(weight > 0) || !isfinite(weight))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "threshold_slopes: weights must be positive");
  }
  if (!pooled || !out || n_labels != n || (n && !labels) || (n && p && !design.data) ||
      pooled->coefficients.size != p || !valid_view(pooled->coefficients))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "threshold_slopes: sizes do not match");
  const size_t q = pooled->cutpoints.size;
  if (q > SIZE_MAX - p || pooled->covariance.rows != q + p || pooled->covariance.cols < q + p ||
      (q + p && !pooled->covariance.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "threshold_slopes: the pooled fit has no covariance");
  if (!(level > 0 && level < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "threshold_slopes: level must be in (0, 1)");
  if (!n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "threshold_slopes: labels do not match the pooled fit");
  if (q == SIZE_MAX || p == SIZE_MAX || p > SIZE_MAX / (q + 1)) return no_memory();
  const size_t width = p + 1;
  if (width > SIZE_MAX / width || n > SIZE_MAX / width) return no_memory();
  int64_t* classes = allocate(n, sizeof(*classes));
  double* design_data = allocate(n * width, sizeof(*design_data));
  double* work = allocate(width, 2 * sizeof(double));
  double* information = allocate(width * width, 2 * sizeof(double));
  datamunge_cvec_f64* rows = allocate(width, sizeof(*rows));
  datamunge_stats_ThresholdSlopes result = {0};
  result.estimate = allocate((q + 1) * p, 3 * sizeof(double));
  datamunge_status status = DATAMUNGE_OK;
  if (!classes || !design_data || !work || !information || !rows || !result.estimate) {
    status = no_memory();
    goto done;
  }
  memcpy(classes, labels, n * sizeof(*classes));
  qsort(classes, n, sizeof(*classes), compare_ordinal_label);
  size_t unique = 1;
  for (size_t i = 1; i < n; ++i)
    if (classes[i] != classes[unique - 1]) classes[unique++] = classes[i];
  if (unique != q + 1) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "threshold_slopes: labels do not match the pooled fit");
    goto done;
  }
  result.splits = q;
  result.coefficients = p;
  result.lower = result.estimate + q * p;
  result.upper = result.lower + q * p;
  result.pooled = result.upper + q * p;
  result.pooled_lower = result.pooled + p;
  result.pooled_upper = result.pooled_lower + p;

  for (size_t i = 0; i < n; ++i) {
    design_data[i * width] = 1;
    for (size_t j = 0; j < p; ++j)
      design_data[i * width + j + 1] = datamunge_cmat_f64_get(design, i, j);
  }
  for (size_t j = 0; j < width; ++j) rows[j] = datamunge_cvec_f64_of(information + j * width, width);
  SplitWorkspace workspace = {datamunge_cmat_f64_of(design_data, n, width), weights, work, work + width,
                              information, information + width * width, rows};
  double z;
  status = normal_quantile(.5 + level / 2, &z);
  if (status != DATAMUNGE_OK) goto done;
  for (size_t k = 0; k < q; ++k) {
    status = split_logistic_fit(&workspace, labels, classes[k]);
    if (status != DATAMUNGE_OK) goto done;
    for (size_t j = 0; j < p; ++j) {
      const double se = sqrt(workspace.covariance[(j + 1) * width + j + 1]);
      const double b = workspace.estimate[j + 1];
      result.estimate[k * p + j] = b;
      result.lower[k * p + j] = b - z * se;
      result.upper[k * p + j] = b + z * se;
    }
  }
  for (size_t j = 0; j < p; ++j) {
    const double se = sqrt(datamunge_cmat_f64_get(pooled->covariance, q + j, q + j));
    const double b = datamunge_cvec_f64_get(pooled->coefficients, j);
    result.pooled[j] = b;
    result.pooled_lower[j] = b - z * se;
    result.pooled_upper[j] = b + z * se;
  }
  datamunge_stats_ThresholdSlopes_clear(out);
  *out = result;
  result = (datamunge_stats_ThresholdSlopes){0};
done:
  datamunge_stats_ThresholdSlopes_clear(&result);
  datamunge_free(classes);
  datamunge_free(design_data);
  datamunge_free(work);
  datamunge_free(information);
  datamunge_free(rows);
  return status;
}

datamunge_status datamunge_stats_plot_threshold_slope(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_ThresholdSlopePanel* panel) {
  if (!panel || !panel->estimate.size || !panel->splits ||
      panel->lower.size != panel->estimate.size || panel->upper.size != panel->estimate.size ||
      !valid_view(panel->estimate) || !valid_view(panel->lower) || !valid_view(panel->upper))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_threshold_slopes: nothing to draw");
  const size_t n = panel->estimate.size;
  const double extent[] = {-.5, (double)n - .5};
  const double pooled_lower[] = {panel->pooled_lower, panel->pooled_lower};
  const double pooled_upper[] = {panel->pooled_upper, panel->pooled_upper};
  const datamunge_plot_RGB red = DATAMUNGE_STATS_PLOT_RED, blue = DATAMUNGE_STATS_PLOT_BLUE;
  DATAMUNGE_TRY(datamunge_plot_ribbon(plot, extent, 2, pooled_lower, 2, pooled_upper, 2,
      (datamunge_plot_RGB){220, 38, 38, .15}));
  DATAMUNGE_TRY(datamunge_plot_abline(plot, panel->pooled, 0, red, 1.8));
  double* x = allocate(n, 4 * sizeof(double));
  if (!x) return no_memory();
  double* estimate = x + n;
  double* lower = estimate + n;
  double* upper = lower + n;
  for (size_t i = 0; i < n; ++i) {
    x[i] = (double)i;
    estimate[i] = datamunge_cvec_f64_get(panel->estimate, i);
    lower[i] = datamunge_cvec_f64_get(panel->lower, i);
    upper[i] = datamunge_cvec_f64_get(panel->upper, i);
  }
  datamunge_status status = datamunge_plot_error_bars(plot, x, n, lower, n, upper, n, .12, blue, 2);
  if (status == DATAMUNGE_OK) status = points(plot, x, estimate, n, blue, 7);
  if (status == DATAMUNGE_OK) status = datamunge_plot_x_ticks(plot, x, n, panel->splits, n);
  datamunge_free(x);
  DATAMUNGE_TRY(status);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(plot), extent[0], extent[1]));
  return plot_titles(plot, panel->name, "Binary split", "Slope (log odds)");
}

datamunge_status datamunge_stats_likelihood_profile(double estimate, double standard_error,
    datamunge_stats_ProfileFn profile, void* user, double level, size_t points, double width, double lower_bound,
    double upper_bound, datamunge_stats_LikelihoodPlotSummary* out, double** trace) {
  if (!(lower_bound <= estimate && estimate <= upper_bound))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "likelihood_profile: the bounds must contain the estimate");
  if (!(standard_error > 0) || !isfinite(standard_error))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "likelihood_profile: standard error must be positive");
  if (points < 5 || !(width > 0) || !(level > 0 && level < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "likelihood_profile: need at least five points, positive width and level in (0, 1)");
  if (!profile || !out || !trace)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "likelihood_profile: missing profile or output storage");

  double maximum;
  DATAMUNGE_TRY(profile(user, estimate, &maximum));
  const datamunge_stats_ProfileLikelihoodOptions options = {level, lower_bound, upper_bound, standard_error,
                                                            1e-8, 64, 128};
  datamunge_stats_ProfileLikelihoodInterval interval;
  DATAMUNGE_TRY(datamunge_stats_profile_likelihood_interval(estimate, profile, user, &options, &interval));
  const double lower = interval.lower.value, upper = interval.upper.value;
  double z;
  DATAMUNGE_TRY(normal_quantile(.5 + level / 2, &z));
  double half = width * standard_error;
  if (isfinite(lower) && half < 1.15 * (estimate - lower)) half = 1.15 * (estimate - lower);
  if (isfinite(upper) && half < 1.15 * (upper - estimate)) half = 1.15 * (upper - estimate);
  const double start = estimate - half, end = estimate + half;
  double* value = allocate(points, 2 * sizeof(double));
  if (!value) return no_memory();
  double* log_likelihood = value + points;
  datamunge_stats_detail_linspace(start < lower_bound ? lower_bound : start,
                                upper_bound < end ? upper_bound : end, points, value);
  for (size_t i = 0; i < points; ++i) {
    const datamunge_status status = profile(user, value[i], &log_likelihood[i]);
    if (status != DATAMUNGE_OK) {
      datamunge_free(value);
      return status;
    }
  }
  *out = (datamunge_stats_LikelihoodPlotSummary){estimate, standard_error, maximum, lower, upper,
      estimate - z * standard_error, estimate + z * standard_error, level};
  *trace = value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_likelihood_profile(datamunge_plot_PlotBuilder* plot, datamunge_text parameter,
    const datamunge_stats_LikelihoodPlotSummary* profile, datamunge_cvec_f64 value, datamunge_cvec_f64 log_likelihood) {
  if (!value.size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_likelihood_profile: empty profile");
  if (!plot || !profile || value.size != log_likelihood.size || !valid_view(value) || !valid_view(log_likelihood))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_likelihood_profile: invalid summary or grid");
  double cut;
  DATAMUNGE_TRY(datamunge_random_chi_squared_quantile(profile->level, 1, &cut));
  const double top = 3.0 * cut;
  double* curves = allocate(value.size, 4 * sizeof(double));
  if (!curves) return no_memory();
  double* x = curves;
  double* drop = x + value.size;
  double* wx = drop + value.size;
  double* wald = wx + value.size;
  size_t n = 0, nw = 0;
  for (size_t i = 0; i < value.size; ++i) {
    const double v = datamunge_cvec_f64_get(value, i);
    const double d = 2 * (profile->max_log_likelihood - datamunge_cvec_f64_get(log_likelihood, i));
    if (isfinite(d) && d <= top) {
      x[n] = v;
      drop[n++] = d;
    }
    const double q = pow((v - profile->estimate) / profile->standard_error, 2);
    if (q <= top) {
      wx[nw] = v;
      wald[nw++] = q;
    }
  }
  const datamunge_text label = {0};
  const datamunge_plot_RGB grey = DATAMUNGE_STATS_PLOT_GREY, blue = DATAMUNGE_STATS_PLOT_BLUE;
  datamunge_status status = datamunge_plot_line(plot, wx, nw, wald, nw, label, grey, 2.0);
  if (status == DATAMUNGE_OK) status = datamunge_plot_line(plot, x, n, drop, n, label, blue, 2.5);
  datamunge_free(curves);
  if (status != DATAMUNGE_OK) return status;

  const datamunge_plot_RGB red = DATAMUNGE_STATS_PLOT_RED, light = DATAMUNGE_STATS_PLOT_LIGHT;
  DATAMUNGE_TRY(datamunge_plot_abline(plot, cut, 0, red, 1.2));
  DATAMUNGE_TRY(datamunge_plot_abline_v(plot, profile->lower, blue, 1));
  DATAMUNGE_TRY(datamunge_plot_abline_v(plot, profile->upper, blue, 1));
  DATAMUNGE_TRY(datamunge_plot_abline_v(plot, profile->wald_lower, light, 1));
  DATAMUNGE_TRY(datamunge_plot_abline_v(plot, profile->wald_upper, light, 1));
  const datamunge_text labels[] = {datamunge_text_of("profile likelihood ratio"), datamunge_text_of("Wald (quadratic)")};
  const datamunge_plot_RGB colors[] = {blue, grey};
  DATAMUNGE_TRY(datamunge_plot_legend(plot, labels, 2, colors, 2));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot), 0, top));
  char low[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], high[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  char wlow[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], whigh[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  char subtitle[sizeof(low) + sizeof(high) + sizeof(wlow) + sizeof(whigh) + 64];
  datamunge_plot_format_value(profile->lower, 3, low, sizeof(low));
  datamunge_plot_format_value(profile->upper, 3, high, sizeof(high));
  datamunge_plot_format_value(profile->wald_lower, 3, wlow, sizeof(wlow));
  datamunge_plot_format_value(profile->wald_upper, 3, whigh, sizeof(whigh));
  const double percent = 100 * profile->level;
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "%.0f%% intervals: likelihood ratio [%s, %s], Wald [%s, %s]",
      percent, low, high, wlow, whigh);
  if (restore) (void)fesetround(rounding);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Profile likelihood")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, parameter));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("2 × drop in log likelihood"));
}

/** @brief Interpolates the first sampled crossing outwards from the maximum. */
static double tweedie_crossing(const double* power, const double* likelihood, double cutoff, size_t a, size_t b) {
  return power[a] + (cutoff - likelihood[a]) * (power[b] - power[a]) / (likelihood[b] - likelihood[a]);
}

/** @brief Draws the finite profile and nearest cutoff crossings on either side of its maximum. */
static datamunge_status plot_finite_tweedie(datamunge_plot_PlotBuilder* plot, double estimate, double level,
    const double* power, const double* likelihood, size_t count, size_t best) {
  double cut;
  DATAMUNGE_TRY(datamunge_random_chi_squared_quantile(level, 1, &cut));
  const double cutoff = likelihood[best] - cut / 2;
  double low = NAN, high = NAN;
  for (size_t i = best; i-- > 0;) {
    if (likelihood[i] < cutoff) {
      low = tweedie_crossing(power, likelihood, cutoff, i, i + 1);
      break;
    }
  }
  for (size_t i = best + 1; i < count; ++i) {
    if (likelihood[i] < cutoff) {
      high = tweedie_crossing(power, likelihood, cutoff, i - 1, i);
      break;
    }
  }
  const datamunge_plot_RGB blue = DATAMUNGE_STATS_PLOT_BLUE, red = DATAMUNGE_STATS_PLOT_RED;
  const datamunge_plot_RGB grey = DATAMUNGE_STATS_PLOT_GREY, light = DATAMUNGE_STATS_PLOT_LIGHT;
  DATAMUNGE_TRY(line(plot, power, likelihood, count, blue, 2.2));
  DATAMUNGE_TRY(points(plot, power, likelihood, count, blue, 4.5));
  DATAMUNGE_TRY(datamunge_plot_abline(plot, cutoff, 0, red, 1.2));
  DATAMUNGE_TRY(datamunge_plot_abline_v(plot, estimate, grey, 1.2));
  if (isfinite(low)) DATAMUNGE_TRY(datamunge_plot_abline_v(plot, low, light, 1));
  if (isfinite(high)) DATAMUNGE_TRY(datamunge_plot_abline_v(plot, high, light, 1));

  char lower[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE] = "search bound";
  char upper[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE] = "search bound";
  char subtitle[3 * DATAMUNGE_PLOT_FORMAT_VALUE_SIZE + 64];
  const double percent = 100 * level;
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  if (isfinite(low)) datamunge_text_snprintf(lower, sizeof(lower), "%.3f", low);
  if (isfinite(high)) datamunge_text_snprintf(upper, sizeof(upper), "%.3f", high);
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "estimated power %.3f; %.0f%% interval [%s, %s]",
      estimate, percent, lower, upper);
  if (restore) (void)fesetround(rounding);
  DATAMUNGE_TRY(plot_titles(plot, datamunge_text_of("Profile likelihood of the variance power"),
                            "Variance power p", "Profile log likelihood"));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle));
}

datamunge_status datamunge_stats_plot_tweedie_profile(datamunge_plot_PlotBuilder* plot, double estimate,
    const datamunge_stats_TweedieProfilePoint* profile, size_t count, double level) {
  if (count < 3 || !profile)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_tweedie_profile: need at least three profile points");
  double* power = allocate(count, 2 * sizeof(double));
  if (!power) return no_memory();
  double* likelihood = power + count;
  size_t finite_count = 0, best = 0;
  for (size_t i = 0; i < count; ++i) {
    if (!isfinite(profile[i].log_likelihood)) continue;
    power[finite_count] = profile[i].power;
    likelihood[finite_count] = profile[i].log_likelihood;
    if (likelihood[best] < likelihood[finite_count]) best = finite_count;
    ++finite_count;
  }
  const datamunge_status status = finite_count < 3 ?
      datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_tweedie_profile: need at least three finite profile points") :
      plot_finite_tweedie(plot, estimate, level, power, likelihood, finite_count, best);
  datamunge_free(power);
  return status;
}

/** @brief Adds the correlation heatmap using the same visit labels on both axes. */
static datamunge_status gee_heatmap(datamunge_plot_PlotBuilder* plot, datamunge_stats_GEECorrelation correlation,
    double parameter, size_t count) {
  datamunge_plot_RGB palette[DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE];
  DATAMUNGE_TRY(datamunge_plot_diverging_colors(DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE, palette));
  datamunge_plot_HeatmapOptions options = datamunge_plot_HeatmapOptions_default();
  DATAMUNGE_TRY(datamunge_plot_ColorScale_diverging(-1, 1, 0, palette, DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE,
                                                  &options.scale));
  if (count == SIZE_MAX || count > SIZE_MAX / sizeof(double)) return no_memory();
  double* matrix = allocate(count + 1, count * sizeof(double));
  datamunge_cvec_f64* rows = allocate(count, sizeof(*rows));
  datamunge_text* labels = allocate(count, sizeof(*labels));
  char (*text)[3 * sizeof(size_t) + 1] = allocate(count, sizeof(*text));
  datamunge_status status = DATAMUNGE_OK;
  if (!matrix || !rows || !labels || !text) {
    status = no_memory();
    goto done;
  }

  double* lag = matrix + count * count;
  lag[0] = 1;
  for (size_t i = 1; i < count; ++i) {
    lag[i] = correlation == DATAMUNGE_STATS_GEE_EXCHANGEABLE ? parameter :
             correlation == DATAMUNGE_STATS_GEE_AR1 ? pow(parameter, (double)i) : 0;
  }
  for (size_t i = 0; i < count; ++i) {
    double* row = matrix + i * count;
    for (size_t j = 0; j < count; ++j) row[j] = lag[i < j ? j - i : i - j];
    rows[i] = datamunge_cvec_f64_of(row, count);
    datamunge_text_snprintf(text[i], sizeof(text[i]), "%zu", i + 1);
    labels[i] = datamunge_text_of(text[i]);
  }
  options.row_labels = options.col_labels = labels;
  options.n_row_labels = options.n_col_labels = count;
  options.has_scale = true;
  options.show_values = count <= 8;
  options.color_bar_label = datamunge_text_of("correlation");
  status = datamunge_plot_add_heatmap(plot, rows, count, &options);
done:
  datamunge_free(matrix);
  datamunge_free(rows);
  datamunge_free(labels);
  datamunge_free(text);
  if (status != DATAMUNGE_OK) return status;
  const char* kind = correlation == DATAMUNGE_STATS_GEE_EXCHANGEABLE ? "exchangeable" :
                     correlation == DATAMUNGE_STATS_GEE_AR1 ? "AR(1)" : "independence";
  char subtitle[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE + 32];
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "%s, parameter %.3f", kind, parameter);
  if (restore) (void)fesetround(rounding);
  DATAMUNGE_TRY(plot_titles(plot, datamunge_text_of("Working correlation"), "Visit", "Visit"));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle));
}

/** @brief Plots the square roots of the two covariance diagonals. */
static datamunge_status gee_standard_errors(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 model,
    datamunge_cmat_f64 sandwich, const datamunge_text* names, size_t count) {
  double* m = allocate(count, 2 * sizeof(double));
  if (!m) return no_memory();
  double* s = m + count;
  size_t max_m = 0, max_s = 0;
  for (size_t j = 0; j < count; ++j) {
    m[j] = sqrt(datamunge_cmat_f64_get(model, j, j));
    s[j] = sqrt(datamunge_cmat_f64_get(sandwich, j, j));
    if (m[max_m] < m[j]) max_m = j;
    if (s[max_s] < s[j]) max_s = j;
  }
  const double high = 1.15 * (m[max_m] < s[max_s] ? s[max_s] : m[max_m]);
  datamunge_status status = datamunge_plot_abline(plot, 0, 1, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_GREY, 1.2);
  if (status == DATAMUNGE_OK) status = points(plot, m, s, count, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_BLUE, 7);
  for (size_t j = 0; j < count && status == DATAMUNGE_OK; ++j)
    status = datamunge_plot_text(plot, m[j], s[j] + .05 * high, names[j],
                                (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 10, .5);
  datamunge_free(m);
  if (status != DATAMUNGE_OK) return status;
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, 0, high));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, 0, high));
  DATAMUNGE_TRY(plot_titles(plot, datamunge_text_of("Standard errors"), "Model-based SE", "Sandwich SE"));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE,
                                datamunge_text_of("off the line: the working correlation is wrong"));
}

datamunge_status datamunge_stats_plot_gee_correlation(datamunge_plot_PlotBuilder* working,
    datamunge_plot_PlotBuilder* standard_errors, datamunge_stats_GEECorrelation correlation, double parameter,
    size_t cluster_size, datamunge_cmat_f64 model_covariance, datamunge_cmat_f64 sandwich_covariance,
    const datamunge_text* names, size_t count) {
  if (!cluster_size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gee_correlation: cluster size must be positive");
  if (!count || !names || model_covariance.rows != count || model_covariance.cols < count ||
      sandwich_covariance.rows != count || sandwich_covariance.cols < count ||
      !model_covariance.data || !sandwich_covariance.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "plot_gee_correlation: one name per coefficient, with both covariances");
  DATAMUNGE_TRY(gee_heatmap(working, correlation, parameter, cluster_size));
  return gee_standard_errors(standard_errors, model_covariance, sandwich_covariance, names, count);
}

datamunge_status datamunge_stats_beta_weighted_residuals(datamunge_cvec_f64 mean, datamunge_cvec_f64 precision,
    datamunge_cvec_f64 response, double* out) {
  if (mean.size != response.size || precision.size != response.size || !valid_view(mean) ||
      !valid_view(precision) || !valid_view(response) || (response.size && !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "beta_weighted_residuals: sizes differ");
  for (size_t i = 0; i < response.size; ++i) {
    const double y = datamunge_cvec_f64_get(response, i);
    if (!(y > 0 && y < 1))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "beta_weighted_residuals: responses must be in (0, 1)");
    const double mu = datamunge_cvec_f64_get(mean, i), phi = datamunge_cvec_f64_get(precision, i);
    const double a = mu * phi, b = (1 - mu) * phi;
    const double observed = log(y / (1 - y));
    const double expected = datamunge_random_digamma(a) - datamunge_random_digamma(b);
    out[i] = (observed - expected) / sqrt(datamunge_random_trigamma(a) + datamunge_random_trigamma(b));
  }
  return DATAMUNGE_OK;
}

/** @brief Draws the standardized residuals and their normal Q-Q plot. */
static datamunge_status beta_residual_panels(datamunge_plot_PlotBuilder* plot, datamunge_plot_PlotBuilder* qq,
    const datamunge_stats_BetaPlotFit* fit, datamunge_cvec_f64 response, double* residual, double* eta) {
  DATAMUNGE_TRY(datamunge_stats_beta_weighted_residuals(fit->fitted_mean, fit->fitted_precision, response, residual));
  for (size_t i = 0; i < response.size; ++i) {
    const double mean = datamunge_cvec_f64_get(fit->fitted_mean, i);
    eta[i] = log(mean / (1 - mean));
  }
  const datamunge_plot_RGB grey = DATAMUNGE_STATS_PLOT_GREY, light = DATAMUNGE_STATS_PLOT_LIGHT;
  DATAMUNGE_TRY(points(plot, eta, residual, response.size, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_POINT, 4.5));
  DATAMUNGE_TRY(datamunge_plot_abline(plot, 0, 0, grey, 1));
  DATAMUNGE_TRY(datamunge_plot_abline(plot, 2, 0, light, 1));
  DATAMUNGE_TRY(datamunge_plot_abline(plot, -2, 0, light, 1));
  DATAMUNGE_TRY(plot_titles(plot, datamunge_text_of("Weighted residuals"), "Linear predictor (logit mean)",
                            "Standardized weighted residual"));
  return datamunge_stats_plot_normal_qq(qq, residual, response.size, datamunge_text_of("Normal QQ of weighted residuals"));
}

/** @brief Sweeps one mean predictor and draws the central 50% and 90% predictive bands. */
static datamunge_status beta_fitted_panel(datamunge_plot_PlotBuilder* plot, const datamunge_stats_BetaPlotFit* fit,
    datamunge_cmat_f64 mean_design, datamunge_cmat_f64 precision_design, datamunge_cvec_f64 response,
    size_t column, datamunge_text x_label, datamunge_cvec_f64 precision_row, double* x, double* y) {
  enum { grid_size = 101 };
  double* sweep = allocate(mean_design.cols, grid_size * sizeof(double));
  double* mean_precision = precision_row.size ? NULL : allocate(precision_design.cols, sizeof(double));
  datamunge_status status = DATAMUNGE_OK;
  if (!sweep || (!precision_row.size && precision_design.cols && !mean_precision)) {
    status = no_memory();
    goto done;
  }
  double values[grid_size], mean[grid_size], precision[grid_size];
  double low90[grid_size], low50[grid_size], high50[grid_size], high90[grid_size];
  status = datamunge_stats_glm_sweep_design(mean_design, column,
      datamunge_mat_f64_of(sweep, grid_size, mean_design.cols), values);
  if (status != DATAMUNGE_OK) goto done;
  if (!precision_row.size) {
    status = datamunge_stats_glm_column_means(precision_design, mean_precision);
    if (status != DATAMUNGE_OK) goto done;
    precision_row = datamunge_cvec_f64_of(mean_precision, precision_design.cols);
  }
  const datamunge_cmat_f64 fixed = {precision_row.data, grid_size, precision_row.size, 0, precision_row.stride};
  status = datamunge_stats_beta_regression_predict(datamunge_cmat_f64_of(sweep, grid_size, mean_design.cols), fixed,
      fit->mean_coefficients.data, fit->mean_coefficients.size, fit->precision_coefficients.data,
      fit->precision_coefficients.size, mean, precision);
  if (status != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < grid_size; ++i) {
    const double a = mean[i] * precision[i], b = (1 - mean[i]) * precision[i];
    if ((status = datamunge_random_beta_quantile(.05, a, b, &low90[i])) != DATAMUNGE_OK ||
        (status = datamunge_random_beta_quantile(.25, a, b, &low50[i])) != DATAMUNGE_OK ||
        (status = datamunge_random_beta_quantile(.75, a, b, &high50[i])) != DATAMUNGE_OK ||
        (status = datamunge_random_beta_quantile(.95, a, b, &high90[i])) != DATAMUNGE_OK)
      goto done;
  }
  for (size_t i = 0; i < response.size; ++i) {
    x[i] = datamunge_cmat_f64_get(mean_design, i, column);
    y[i] = datamunge_cvec_f64_get(response, i);
  }
  status = datamunge_plot_ribbon(plot, values, grid_size, low90, grid_size, high90, grid_size,
                                (datamunge_plot_RGB){37, 99, 235, .14});
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_ribbon(plot, values, grid_size, low50, grid_size, high50, grid_size,
                                  (datamunge_plot_RGB){37, 99, 235, .22});
  if (status == DATAMUNGE_OK)
    status = points(plot, x, y, response.size, (datamunge_plot_RGB){17, 24, 39, .55}, 4.5);
  if (status == DATAMUNGE_OK)
    status = line(plot, values, mean, grid_size, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_BLUE, 2.5);
done:
  datamunge_free(sweep);
  datamunge_free(mean_precision);
  if (status != DATAMUNGE_OK) return status;
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Fitted mean")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE,
                                        datamunge_text_of("bands: 50% and 90% of the fitted beta distribution")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x_label));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Response"));
}

datamunge_status datamunge_stats_plot_beta_regression(datamunge_plot_PlotBuilder* fitted,
    datamunge_plot_PlotBuilder* residuals, datamunge_plot_PlotBuilder* qq, const datamunge_stats_BetaPlotFit* fit,
    datamunge_cmat_f64 mean_design, datamunge_cmat_f64 precision_design, datamunge_cvec_f64 response,
    size_t column, datamunge_text x_label, datamunge_cvec_f64 precision_row) {
  if (mean_design.rows != response.size || precision_design.rows != response.size || !valid_view(response))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_beta_regression: sizes differ");
  if ((precision_row.size && precision_row.size != precision_design.cols) || !valid_view(precision_row))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "plot_beta_regression: one precision value per precision-design column");
  if (!fit || !valid_view(fit->mean_coefficients) || !valid_view(fit->precision_coefficients) ||
      (fit->mean_coefficients.size && fit->mean_coefficients.stride != 1) ||
      (fit->precision_coefficients.size && fit->precision_coefficients.stride != 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "beta regression: incompatible prediction inputs");
  double* scratch = allocate(response.size ? response.size : 1, 2 * sizeof(double));
  if (!scratch) return no_memory();
  datamunge_status status = beta_fitted_panel(fitted, fit, mean_design, precision_design, response, column, x_label,
                                             precision_row, scratch, scratch + response.size);
  if (status == DATAMUNGE_OK)
    status = beta_residual_panels(residuals, qq, fit, response, scratch, scratch + response.size);
  datamunge_free(scratch);
  return status;
}

/** @brief Height of the equilateral unit triangle, rounded to binary64. */
static const double ternary_height = 0x1.bb67ae8584caap-1;

datamunge_status datamunge_stats_ternary_xy(double a, double b, double c, double xy[2]) {
  const double total = a + b + c;
  if (!xy || a < 0 || b < 0 || c < 0 || total <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ternary_xy: parts must be nonnegative and not all zero");
  xy[0] = (b + .5 * c) / total;
  xy[1] = ternary_height * c / total;
  return DATAMUNGE_OK;
}

/** @brief Draws one ternary grid segment with endpoints specified in composition coordinates. */
static datamunge_status ternary_segment(datamunge_plot_PlotBuilder* plot, const double a[3], const double b[3]) {
  double left[2], right[2];
  DATAMUNGE_TRY(datamunge_stats_ternary_xy(a[0], a[1], a[2], left));
  DATAMUNGE_TRY(datamunge_stats_ternary_xy(b[0], b[1], b[2], right));
  return datamunge_plot_segments(plot, left, 1, left + 1, 1, right, 1, right + 1, 1,
                                 (datamunge_plot_RGB){209, 213, 219, 1}, 1);
}

datamunge_status datamunge_stats_ternary_frame(datamunge_plot_PlotBuilder* plot, const datamunge_text parts[3]) {
  if (!plot || !parts) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ternary_frame: missing plot or labels");
  for (int k = 1; k < 5; ++k) {
    const double t = .2 * k, s = 1 - t;
    DATAMUNGE_TRY(ternary_segment(plot, (const double[]){t, s, 0}, (const double[]){t, 0, s}));
    DATAMUNGE_TRY(ternary_segment(plot, (const double[]){s, t, 0}, (const double[]){0, t, s}));
    DATAMUNGE_TRY(ternary_segment(plot, (const double[]){s, 0, t}, (const double[]){0, s, t}));
  }
  const double x[] = {0, 1, .5}, y[] = {0, 0, ternary_height};
  const datamunge_plot_RGB ink = DATAMUNGE_STATS_PLOT_INK;
  DATAMUNGE_TRY(datamunge_plot_polygon(plot, x, 3, y, 3, ink, false));
  DATAMUNGE_TRY(datamunge_plot_text(plot, -.02, -.06, parts[0], ink, 14, .5));
  DATAMUNGE_TRY(datamunge_plot_text(plot, 1.02, -.06, parts[1], ink, 14, .5));
  DATAMUNGE_TRY(datamunge_plot_text(plot, .5, ternary_height + .05, parts[2], ink, 14, .5));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  settings->hide_axes = true;
  settings->show_grid = false;
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, -.12, 1.12));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, -.12, ternary_height + .1));
  datamunge_plot_PlotSettings_set_size(settings, 640, 600);
  return DATAMUNGE_OK;
}

/** @brief Projects the first three columns of each observation or prediction. */
static datamunge_status ternary_coordinates(datamunge_cmat_f64 data, double* x, double* y) {
  for (size_t i = 0; i < data.rows; ++i) {
    double xy[2];
    DATAMUNGE_TRY(datamunge_stats_ternary_xy(datamunge_cmat_f64_get(data, i, 0),
        datamunge_cmat_f64_get(data, i, 1), datamunge_cmat_f64_get(data, i, 2), xy));
    x[i] = xy[0];
    y[i] = xy[1];
  }
  return DATAMUNGE_OK;
}

/** @brief Labels the three marked path positions and sets the figure subtitle. */
static datamunge_status dirichlet_labels(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 values,
    datamunge_text x_label, const double* x, const double* y) {
  const datamunge_plot_RGB red = DATAMUNGE_STATS_PLOT_RED, ink = DATAMUNGE_STATS_PLOT_INK;
  datamunge_text_buffer text = {0};
  const size_t last = values.size - 1;
  const size_t marks[] = {last / 4, last / 2, 3 * last / 4};
  datamunge_status status = DATAMUNGE_OK;
  char number[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  for (size_t i = 0; i < 3 && status == DATAMUNGE_OK; ++i) {
    const size_t k = marks[i];
    status = points(plot, x + k, y + k, 1, red, 7);
    if (status != DATAMUNGE_OK) break;
    text.size = 0;
    datamunge_text_append(&text, x_label);
    datamunge_text_append(&text, datamunge_text_of(" = "));
    const size_t len = datamunge_plot_format_value(datamunge_cvec_f64_get(values, k), 1, number, sizeof(number));
    datamunge_text_append(&text, (datamunge_text){number, len});
    status = text.failed ? no_memory() : datamunge_plot_text(plot, x[k] + .04 + .0085 * (double)text.size,
        y[k], (datamunge_text){text.data, text.size}, ink, 11, .5);
  }
  if (status == DATAMUNGE_OK) {
    text.size = 0;
    datamunge_text_append(&text, datamunge_text_of("blue path: fitted mean as "));
    datamunge_text_append(&text, x_label);
    datamunge_text_append(&text, datamunge_text_of(" rises from "));
    const size_t first_len = datamunge_plot_format_value(datamunge_cvec_f64_get(values, 0), 2, number, sizeof(number));
    datamunge_text_append(&text, (datamunge_text){number, first_len});
    datamunge_text_append(&text, datamunge_text_of(" to "));
    const size_t last_len = datamunge_plot_format_value(datamunge_cvec_f64_get(values, last), 2, number, sizeof(number));
    datamunge_text_append(&text, (datamunge_text){number, last_len});
    status = text.failed ? no_memory() :
        datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, (datamunge_text){text.data, text.size});
  }
  datamunge_text_buffer_free(&text);
  return status;
}

/** @brief Draws an observed composition cloud and the supplied fitted path. */
static datamunge_status dirichlet_layers(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 response,
    datamunge_cmat_f64 fitted, datamunge_cvec_f64 values, const datamunge_text parts[3], datamunge_text x_label) {
  DATAMUNGE_TRY(datamunge_stats_ternary_frame(plot, parts));
  const size_t count = response.rows > fitted.rows ? response.rows : fitted.rows;
  double* x = allocate(count, 2 * sizeof(double));
  if (!x) return no_memory();
  double* y = x + count;
  datamunge_status status = ternary_coordinates(response, x, y);
  if (status == DATAMUNGE_OK)
    status = points(plot, x, y, response.rows, (datamunge_plot_RGB){107, 114, 128, .55}, 4.5);
  if (status == DATAMUNGE_OK) status = ternary_coordinates(fitted, x, y);
  if (status == DATAMUNGE_OK) status = line(plot, x, y, fitted.rows, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_BLUE, 3);
  if (status == DATAMUNGE_OK) status = dirichlet_labels(plot, values, x_label, x, y);
  datamunge_free(x);
  if (status != DATAMUNGE_OK) return status;
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Fitted compositions")));
  return datamunge_plot_PlotSettings_set_margins(datamunge_plot_settings(plot), 40, 40, 96, 30);
}

datamunge_status datamunge_stats_plot_dirichlet_path(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_DirichletPlotFit* fit, datamunge_cmat_f64 response, datamunge_cmat_f64 path_mean_design,
    datamunge_cmat_f64 path_precision_design, datamunge_cvec_f64 values, const datamunge_text parts[3],
    datamunge_text x_label) {
  if (response.cols != 3 || (response.rows && !response.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_dirichlet_path: the response must have three parts");
  if (values.size < 2 || path_mean_design.rows != values.size || path_precision_design.rows != values.size ||
      !valid_view(values))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_dirichlet_path: need at least two path rows of matching sizes");
  if (!fit || fit->mean_coefficients.cols < 3 || fit->base >= fit->mean_coefficients.cols ||
      (fit->mean_coefficients.rows && !fit->mean_coefficients.data) || !valid_view(fit->precision_coefficients) ||
      (fit->precision_coefficients.size && fit->precision_coefficients.stride != 1) ||
      (path_mean_design.cols && !path_mean_design.data) || (path_precision_design.cols && !path_precision_design.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DirichletRegression::predict: design shapes do not match the fit");
  const size_t d = fit->mean_coefficients.cols;
  if (values.size > SIZE_MAX / sizeof(double)) return no_memory();
  double* means = allocate(d, values.size * sizeof(double));
  if (!means) return no_memory();
  datamunge_status status = datamunge_stats_dirichlet_predict(fit->mean_coefficients, fit->precision_coefficients.data,
      fit->precision_coefficients.size, fit->base, path_mean_design, path_precision_design, means, NULL, NULL);
  if (status == DATAMUNGE_OK)
    status = dirichlet_layers(plot, response, datamunge_cmat_f64_of(means, values.size, d), values, parts, x_label);
  datamunge_free(means);
  return status;
}

datamunge_status datamunge_stats_plot_dirichlet_paths(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_DirichletPlotFit* fit, datamunge_cmat_f64 mean_design, datamunge_cmat_f64 precision_design,
    datamunge_cmat_f64 response, size_t column, const datamunge_text parts[3], datamunge_text x_label) {
  if (response.rows != mean_design.rows || precision_design.rows != mean_design.rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_dirichlet_paths: sizes differ");
  enum { grid_size = 101 };
  double values[grid_size];
  double* sweep = allocate(mean_design.cols, grid_size * sizeof(double));
  double* precision = allocate(precision_design.cols, sizeof(double));
  datamunge_status status;
  if (!sweep || (precision_design.cols && !precision)) {
    status = no_memory();
  } else {
    status = datamunge_stats_glm_sweep_design(mean_design, column,
        datamunge_mat_f64_of(sweep, grid_size, mean_design.cols), values);
    if (status == DATAMUNGE_OK) status = datamunge_stats_glm_column_means(precision_design, precision);
    if (status == DATAMUNGE_OK) {
      const datamunge_cmat_f64 fixed = {precision, grid_size, precision_design.cols, 0, 1};
      status = datamunge_stats_plot_dirichlet_path(plot, fit, response,
          datamunge_cmat_f64_of(sweep, grid_size, mean_design.cols), fixed, datamunge_cvec_f64_of(values, grid_size),
          parts, x_label);
    }
  }
  datamunge_free(sweep);
  datamunge_free(precision);
  return status;
}

/** @brief Native sampler for a fitted GLM response. */
static datamunge_status draw_glm_response(void* user, datamunge_stats_GLMFamily family, int grouped,
    double mean, double weight, double dispersion, double* out) {
  datamunge_random_Source* random = user;
  switch (family) {
    case DATAMUNGE_STATS_GLM_BINOMIAL:
      if (grouped) {
        const double trials = round(weight);
        if (!(trials >= 0 && trials < ldexp(1.0, CHAR_BIT * (int)sizeof(size_t))))
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "half_normal_envelope: invalid binomial trial count");
        size_t successes;
        DATAMUNGE_TRY(datamunge_random_binomial_variate(random, (size_t)trials, mean, &successes));
        *out = (double)successes;
      } else {
        int success;
        DATAMUNGE_TRY(datamunge_random_bernoulli(random, mean, &success));
        *out = (double)success;
      }
      return DATAMUNGE_OK;
    case DATAMUNGE_STATS_GLM_POISSON: {
      double u;
      size_t count;
      DATAMUNGE_TRY(datamunge_random_uniform01(random, &u));
      DATAMUNGE_TRY(datamunge_random_poisson_quantile(u, mean, &count));
      *out = (double)count;
      return DATAMUNGE_OK;
    }
    case DATAMUNGE_STATS_GLM_GAMMA:
      return datamunge_random_gamma_variate(random, weight / dispersion, mean * dispersion / weight, out);
    default: {
      double z;
      DATAMUNGE_TRY(datamunge_random_normal(random, &z));
      *out = mean + sqrt(dispersion / weight) * z;
      return DATAMUNGE_OK;
    }
  }
}

/** @brief State shared by the refits of one simulated envelope. */
typedef struct GLMEnvelopeSimulation {
  datamunge_stats_FormulaFrame frame;                /**< Frame with the working response substituted. */
  const datamunge_stats_GLMEnvelopeRefit* refit;     /**< Parsed formula, controls and fitted rows. */
  const datamunge_stats_GLMResidualData* model;     /**< Borrowed source fit columns. */
  datamunge_stats_GLMOptions options;                /**< Refit controls. */
  datamunge_stats_GLMEnvelopeDraw draw;              /**< Native or user-provided sampler. */
  void* user;                                       /**< Sampler state. */
  double* response;                                 /**< Writable values of the response column. */
  int grouped;                                      /**< Whether to simulate grouped binomial responses. */
} GLMEnvelopeSimulation;

/** @brief Updates the retained rows, refits, and copies the next standardized residual vector. */
static datamunge_status simulate_glm_envelope(void* context, size_t iteration, double* out, size_t count) {
  (void)iteration;
  GLMEnvelopeSimulation* sim = context;
  const datamunge_stats_GLMResidualData* model = sim->model;
  for (size_t i = 0; i < count; ++i) {
    const double weight = model->prior_weight.size ? datamunge_cvec_f64_get(model->prior_weight, i) : 1.0;
    DATAMUNGE_TRY(sim->draw(sim->user, model->family, sim->grouped, datamunge_cvec_f64_get(model->fitted, i),
                            weight, model->dispersion, &sim->response[sim->refit->fitted_rows[i]]));
  }
  datamunge_stats_GLMFormulaFit fit = {0};
  datamunge_status status = datamunge_stats_glm_fit_formula(sim->refit->formula, &sim->frame, &sim->options,
      sim->refit->trials, sim->refit->weights, &fit);
  if (status == DATAMUNGE_OK) {
    if (fit.fit.observations == count) {
      memcpy(out, fit.fit.standardized_residuals, count * sizeof(double));
    } else {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                               "half_normal_envelope: a simulation returned the wrong number of residuals");
    }
  }
  datamunge_stats_GLMFormulaFit_clear(&fit);
  return status;
}

/** @brief Locates the numeric response column in a complete formula frame. */
static size_t envelope_response_column(const datamunge_stats_FormulaFrame* frame, datamunge_text name) {
  if (!name.data || !name.size) return frame->ncols;
  for (size_t i = 0; i < frame->ncols; ++i) {
    const datamunge_text candidate = frame->names[i];
    if (candidate.size == name.size && candidate.data && !memcmp(candidate.data, name.data, name.size)) return i;
  }
  return frame->ncols;
}

datamunge_status datamunge_stats_glm_refit_half_normal(const datamunge_stats_GLMResidualData* model,
    const double* residuals, const datamunge_stats_GLMEnvelopeRefit* refit, size_t simulations, double level,
    uint64_t seed, datamunge_stats_GLMEnvelopeDraw draw, void* user, datamunge_stats_HalfNormalEnvelope* out) {
  if (!model || !refit || !refit->formula || !refit->frame)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "half_normal_envelope: missing GLM or refit frame");
  const datamunge_stats_FormulaFrame* frame = refit->frame;
  const size_t count = model->fitted.size;
  if (frame->first_row || (frame->ncols && (!frame->names || !frame->columns)) ||
      (count && !refit->fitted_rows) || model->observed.size != count ||
      (model->prior_weight.size && model->prior_weight.size != count) ||
      !valid_view(model->fitted) || !valid_view(model->observed) || !valid_view(model->prior_weight))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "half_normal_envelope: invalid fitted data or frame");
  const size_t index = envelope_response_column(frame, refit->formula->response_name);
  if (index == frame->ncols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "half_normal_envelope: response column not found in data");
  const datamunge_dstruct_ColumnView source = frame->columns[index];
  if (source.is_string || source.size < frame->nrows || (frame->nrows && !source.numbers))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "half_normal_envelope: response column must be numeric");
  int grouped = 0;
  for (size_t i = 0; i < count; ++i) {
    const size_t row = refit->fitted_rows[i];
    if (row >= frame->nrows)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "half_normal_envelope: fitted row outside the supplied frame");
    const double observed = datamunge_cvec_f64_get(model->observed, i);
    grouped = grouped || fabs(source.numbers[row] - observed) > 1e-9 * (1 + fabs(observed));
  }
  double* response = allocate(frame->nrows ? frame->nrows : 1, sizeof(double));
  datamunge_dstruct_ColumnView* columns = allocate(frame->ncols, sizeof(*columns));
  unsigned char* valid = source.valid && frame->nrows ? allocate(frame->nrows, sizeof(*valid)) : NULL;
  datamunge_status status = DATAMUNGE_OK;
  if (!response || !columns || (source.valid && frame->nrows && !valid)) {
    status = no_memory();
    goto done;
  }
  if (frame->nrows) memcpy(response, source.numbers, frame->nrows * sizeof(double));
  if (valid) {
    memcpy(valid, source.valid, frame->nrows * sizeof(*valid));
    for (size_t i = 0; i < count; ++i) valid[refit->fitted_rows[i]] = 1;
  }
  memcpy(columns, frame->columns, frame->ncols * sizeof(*columns));
  columns[index] = (datamunge_dstruct_ColumnView){0, frame->nrows, response, NULL, valid};
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, seed);
  datamunge_random_Source random = datamunge_random_MersenneTwister64_source(&engine);
  GLMEnvelopeSimulation sim = {*frame, refit, model,
      refit->options ? *refit->options : datamunge_stats_GLMOptions_default(),
      draw ? draw : draw_glm_response, draw ? user : &random, response, grouped};
  sim.frame.columns = columns;
  if (!refit->options) sim.options.family = model->family;
  status = datamunge_stats_half_normal_envelope(residuals, count, simulate_glm_envelope, &sim, simulations, level, out);
done:
  datamunge_free(valid);
  datamunge_free(columns);
  datamunge_free(response);
  return status;
}

/** @brief Unique source predictor names, in resolved design order. */
typedef struct GLMPlotSources {
  datamunge_text* names; /**< Borrowed strings in an owned array. */
  size_t count;          /**< Number of names. */
  size_t capacity;       /**< Allocated entries. */
} GLMPlotSources;

/** @brief Finds a byte-identical name. */
static size_t plot_source_index(const datamunge_text* names, size_t count, datamunge_text name) {
  for (size_t i = 0; i < count; ++i)
    if (names[i].size == name.size && (!name.size || !memcmp(names[i].data, name.data, name.size))) return i;
  return count;
}

/** @brief Adds a source name once. */
static datamunge_status add_plot_source(GLMPlotSources* sources, datamunge_text name) {
  if (!name.size || plot_source_index(sources->names, sources->count, name) != sources->count) return DATAMUNGE_OK;
  if (sources->count == sources->capacity) {
    if (sources->capacity > SIZE_MAX / (2 * sizeof(datamunge_text))) return no_memory();
    const size_t capacity = sources->capacity ? 2 * sources->capacity : 8;
    datamunge_text* names = datamunge_realloc(sources->names, capacity * sizeof(*names));
    if (!names) return no_memory();
    sources->names = names;
    sources->capacity = capacity;
  }
  sources->names[sources->count++] = name;
  return DATAMUNGE_OK;
}

/** @brief Collects source columns without changing the order in which reference factors expand. */
static datamunge_status collect_plot_sources(GLMPlotSources* sources, const datamunge_stats_ResolvedColumn* column) {
  if (column->kind == DATAMUNGE_STATS_COLUMN_INTERACTION) {
    for (size_t i = 0; i < column->interaction_part_count; ++i)
      DATAMUNGE_TRY(collect_plot_sources(sources, &column->interaction_parts[i]));
  } else if (column->kind == DATAMUNGE_STATS_COLUMN_BSPLINE) {
    for (size_t i = 0; i < column->bspline_column_count; ++i)
      DATAMUNGE_TRY(add_plot_source(sources, column->bspline_columns[i]));
  } else {
    return add_plot_source(sources, column->source_column);
  }
  return DATAMUNGE_OK;
}

/** @brief Finds the fitted levels of a categorical source. */
static const datamunge_stats_CategoricalLevels* plot_factor(const datamunge_stats_DesignInfo* design,
    datamunge_text name) {
  for (size_t i = 0; i < design->categorical_count; ++i) {
    const datamunge_stats_CategoricalLevels* levels = &design->categorical_levels[i];
    if (plot_source_index(&levels->column, 1, name) == 0) return levels;
  }
  return NULL;
}

/** @brief Validates a numeric axis against the resolved design. */
static datamunge_status validate_plot_predictor(const GLMPlotSources* sources, const datamunge_stats_DesignInfo* design,
    datamunge_text name, const char* who) {
  const int length = name.size <= INT_MAX ? (int)name.size : INT_MAX;
  if (plot_source_index(sources->names, sources->count, name) == sources->count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: %.*s is not a predictor of the fit", who, length,
                           name.data ? name.data : "");
  if (plot_factor(design, name))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: %.*s is categorical", who, length, name.data);
  return DATAMUNGE_OK;
}

/** @brief Borrows a numeric source column from the original frame. */
static datamunge_status plot_numeric_source(const datamunge_stats_FormulaFrame* frame, datamunge_text name,
    const datamunge_dstruct_ColumnView** out) {
  const size_t index = plot_source_index(frame->names, frame->ncols, name);
  const int length = name.size <= INT_MAX ? (int)name.size : INT_MAX;
  if (index == frame->ncols)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "DataFrame missing column: %.*s", length, name.data);
  const datamunge_dstruct_ColumnView* column = &frame->columns[index];
  if (column->is_string || (column->size && !column->numbers))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DataFrame column has wrong type, expected numeric: %.*s",
                           length, name.data);
  *out = column;
  return DATAMUNGE_OK;
}

/** @brief Mean over all finite, present source rows, including rows omitted from the fit. */
static double formula_plot_mean(const datamunge_dstruct_ColumnView* column) {
  if (!column->valid) return datamunge_stats_detail_finite_mean(column->numbers, column->size);
  double sum = 0;
  size_t count = 0;
  for (size_t i = 0; i < column->size; ++i)
    if (column->valid[i] && isfinite(column->numbers[i])) {
      sum += column->numbers[i];
      ++count;
    }
  return count ? sum / (double)count : NAN;
}

/** @brief Creates the equal-weight reference grid for a curve or surface. */
static datamunge_status probability_reference_grid(const datamunge_stats_GLMFormulaPlotFit* fit,
    const datamunge_stats_FormulaFrame* frame, const GLMPlotSources* sources, datamunge_text x, const datamunge_text* y,
    const double* xs, const double* ys, size_t n, datamunge_stats_ReferenceGrid* grid) {
  const size_t count = y ? n * n : n, width = sources->count;
  if (count > SIZE_MAX / width) return no_memory();
  datamunge_stats_ReferenceCell* settings = datamunge_calloc(count * width, sizeof(*settings));
  datamunge_stats_ReferenceColumn* defaults = datamunge_calloc(width, sizeof(*defaults));
  datamunge_status status = DATAMUNGE_OK;
  if (!settings || !defaults) {
    status = no_memory();
    goto done;
  }
  const size_t x_index = plot_source_index(sources->names, width, x);
  const size_t y_index = y ? plot_source_index(sources->names, width, *y) : width;
  for (size_t j = 0; j < width; ++j) {
    const datamunge_text name = sources->names[j];
    const datamunge_stats_CategoricalLevels* factor = plot_factor(fit->design, name);
    if (factor) {
      defaults[j] = (datamunge_stats_ReferenceColumn){0, factor->levels, factor->level_count, true};
    } else if (j != x_index && j != y_index) {
      const datamunge_dstruct_ColumnView* column;
      status = plot_numeric_source(frame, name, &column);
      if (status != DATAMUNGE_OK) goto done;
      defaults[j].mean = formula_plot_mean(column);
    }
  }
  for (size_t i = 0; i < count; ++i) {
    datamunge_stats_ReferenceCell* row = settings + i * width;
    row[x_index] = (datamunge_stats_ReferenceCell){.kind = DATAMUNGE_STATS_REFERENCE_NUMBER, .number = xs[y ? i / n : i]};
    if (y) row[y_index] = (datamunge_stats_ReferenceCell){.kind = DATAMUNGE_STATS_REFERENCE_NUMBER, .number = ys[i % n]};
  }
  status = datamunge_stats_reference_grid(defaults, width, settings, count, grid);
done:
  datamunge_free(settings);
  datamunge_free(defaults);
  return status;
}

/** @brief Turns reference cells into borrowed formula columns and evaluates the fitted design. */
static datamunge_status predict_probability_grid(const datamunge_stats_GLMFormulaPlotFit* fit,
    const GLMPlotSources* sources, const datamunge_stats_ReferenceGrid* grid, double* means,
    const datamunge_stats_GLMMeanInterval* interval) {
  const size_t width = sources->count, n = grid->rows;
  datamunge_dstruct_ColumnView* columns = datamunge_calloc(width, sizeof(*columns));
  if (!columns) return no_memory();
  datamunge_status status = DATAMUNGE_OK;
  for (size_t j = 0; j < width; ++j) {
    columns[j].size = n;
    if (n && grid->cells[j].kind == DATAMUNGE_STATS_REFERENCE_LABEL) {
      datamunge_text* labels = allocate(n, sizeof(*labels));
      if (!labels) {
        status = no_memory();
        break;
      }
      for (size_t i = 0; i < n; ++i) labels[i] = grid->cells[i * width + j].label;
      columns[j].is_string = 1;
      columns[j].strings = labels;
    } else {
      double* values = allocate(n, sizeof(*values));
      if (!values) {
        status = no_memory();
        break;
      }
      for (size_t i = 0; i < n; ++i) values[i] = grid->cells[i * width + j].number;
      columns[j].numbers = values;
    }
  }
  if (status == DATAMUNGE_OK) {
    const datamunge_stats_FormulaFrame query = {n, width, sources->names, columns, 0};
    status = datamunge_stats_glm_predict_formula(fit->design, &query, fit->coefficients, fit->family, fit->link,
                                               datamunge_vec_f64_of(means, n), interval);
  }
  for (size_t j = 0; j < width; ++j) {
    datamunge_free((void*)columns[j].numbers);
    datamunge_free((void*)columns[j].strings);
  }
  datamunge_free(columns);
  return status;
}

/** @brief Constructs and plots the shared curve or surface prediction data. */
static datamunge_status plot_logistic_formula(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_GLMFormulaPlotFit* fit, const datamunge_stats_FormulaFrame* frame, datamunge_text x,
    const datamunge_text* y, size_t n, double level) {
  const char* who = y ? "plot_logistic_surface" : "plot_logistic_curve";
  if (!fit || fit->family != DATAMUNGE_STATS_GLM_BINOMIAL)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: fit is not binomial", who);
  if (!fit->design || !frame || frame->first_row || (frame->ncols && (!frame->names || !frame->columns)) ||
      (fit->response.size && !fit->fitted_rows) || !valid_view(fit->response))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: invalid formula fit or data frame", who);

  GLMPlotSources sources = {0};
  datamunge_stats_ReferenceGrid grid = {0};
  double *axis = NULL, *observed = NULL, *means = NULL;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t j = 0; j < fit->design->column_count && status == DATAMUNGE_OK; ++j)
    status = collect_plot_sources(&sources, &fit->design->columns[j]);
  if (status == DATAMUNGE_OK) status = validate_plot_predictor(&sources, fit->design, x, who);
  if (status == DATAMUNGE_OK && y) status = validate_plot_predictor(&sources, fit->design, *y, who);
  if (status != DATAMUNGE_OK) goto done;
  if (y && plot_source_index(y, 1, x) == 0) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_logistic_surface: x and y must differ");
    goto done;
  }
  const datamunge_dstruct_ColumnView *source_x, *source_y = NULL;
  status = plot_numeric_source(frame, x, &source_x);
  if (status == DATAMUNGE_OK && y) status = plot_numeric_source(frame, *y, &source_y);
  if (status != DATAMUNGE_OK) goto done;
  if (y && n > SIZE_MAX / n) {
    status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot_logistic_surface: grid is too large");
    goto done;
  }
  const size_t m = fit->response.size;
  axis = allocate(n, (y ? 2 : 1) * sizeof(double));
  observed = allocate(m, (y ? 3 : 2) * sizeof(double));
  if (!axis || !observed) {
    status = no_memory();
    goto done;
  }
  double* observed_y = y ? observed + 2 * m : NULL;
  for (size_t i = 0; i < m; ++i) {
    const size_t row = fit->fitted_rows[i];
    if (row >= source_x->size || (y && row >= source_y->size)) {
      status = datamunge_error(DATAMUNGE_OUT_OF_RANGE, "NullableColumn index out of range");
      goto done;
    }
    observed[i] = source_x->numbers[row];
    observed[m + i] = datamunge_cvec_f64_get(fit->response, i);
    if (y) observed_y[i] = source_y->numbers[row];
  }
  status = datamunge_stats_glm_probability_axis(datamunge_cvec_f64_of(observed, m), y != NULL, n, axis);
  if (status == DATAMUNGE_OK && y)
    status = datamunge_stats_glm_probability_axis(datamunge_cvec_f64_of(observed_y, m), true, n, axis + n);
  if (status != DATAMUNGE_OK) goto done;

  status = probability_reference_grid(fit, frame, &sources, x, y, axis, y ? axis + n : NULL, n, &grid);
  if (status != DATAMUNGE_OK) goto done;
  if (!y && (!(level > 0 && level < 1) || !isfinite(level))) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: confidence level must be finite and in (0,1)");
    goto done;
  }
  const size_t rows = grid.rows;
  means = allocate(rows, (y ? 1 : 4) * sizeof(double));
  if (!means) {
    status = no_memory();
    goto done;
  }
  datamunge_stats_GLMMeanInterval interval = {0};
  if (!y) {
    interval = (datamunge_stats_GLMMeanInterval){fit->information_inverse, fit->dispersion, fit->df, level,
        datamunge_vec_f64_of(means + rows, rows), datamunge_vec_f64_of(means + 2 * rows, rows),
        datamunge_vec_f64_of(means + 3 * rows, rows)};
  }
  status = predict_probability_grid(fit, &sources, &grid, means, y ? NULL : &interval);
  if (status == DATAMUNGE_OK) {
    const datamunge_stats_GLMPredictionRows predictions = {grid.settings, means, interval.lower.data,
                                                           interval.upper.data, rows};
    const datamunge_stats_GLMObservedPoints points = {observed, observed_y, observed + m, m};
    status = y ? datamunge_stats_plot_logistic_surface(plot, axis, n, axis + n, n, &predictions, &points, x, *y)
               : datamunge_stats_plot_logistic_curve(plot, axis, n, &predictions, &points, level, x);
  }
done:
  datamunge_free(sources.names);
  datamunge_stats_ReferenceGrid_clear(&grid);
  datamunge_free(axis);
  datamunge_free(observed);
  datamunge_free(means);
  return status;
}

datamunge_status datamunge_stats_plot_logistic_formula_curve(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_GLMFormulaPlotFit* fit, const datamunge_stats_FormulaFrame* frame, datamunge_text x,
    double level) {
  return plot_logistic_formula(plot, fit, frame, x, NULL, 101, level);
}

datamunge_status datamunge_stats_plot_logistic_formula_surface(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_GLMFormulaPlotFit* fit, const datamunge_stats_FormulaFrame* frame, datamunge_text x,
    datamunge_text y, size_t resolution) {
  return plot_logistic_formula(plot, fit, frame, x, &y, resolution < 8 ? 8 : resolution, 0);
}

/** @brief Tests the exact intercept label emitted by formula designs. */
static bool plot_intercept(datamunge_text name) {
  const char intercept[] = "(Intercept)";
  return name.size == sizeof(intercept) - 1 && name.data && !memcmp(name.data, intercept, name.size);
}

datamunge_status datamunge_stats_glm_interval_terms(const datamunge_text* names, datamunge_cvec_f64 beta,
    datamunge_cvec_f64 se, datamunge_stats_GLMFamily family, size_t df, double level, bool intercept,
    datamunge_stats_CoefficientEstimateView* out, size_t* count) {
  if (!(level > 0 && level < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "coefficient_set: level must be in (0, 1)");
  if (!count || (beta.size && (!names || !out)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "coefficient_set: one name per coefficient");
  double* lower = allocate(beta.size, 2 * sizeof(double));
  if (!lower) return no_memory();
  double* upper = lower + beta.size;
  const datamunge_status status = datamunge_stats_glm_coefficient_intervals(beta, se, family, df, level,
      datamunge_vec_f64_of(lower, beta.size), datamunge_vec_f64_of(upper, beta.size));
  if (status == DATAMUNGE_OK) {
    size_t used = 0;
    for (size_t i = 0; i < beta.size; ++i)
      if (intercept || !plot_intercept(names[i]))
        out[used++] = (datamunge_stats_CoefficientEstimateView){names[i], datamunge_cvec_f64_get(beta, i),
                                                               lower[i], upper[i]};
    *count = used;
  }
  datamunge_free(lower);
  return status;
}

datamunge_status datamunge_stats_firth_interval_terms(const datamunge_text* names, datamunge_cvec_f64 beta,
    const datamunge_stats_ProfileLikelihoodInterval* intervals, size_t n_intervals, bool intercept,
    datamunge_stats_CoefficientEstimateView* out, size_t* count) {
  if (!count || !valid_view(beta) || (beta.size && (!names || !out)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "coefficient_set: one name per coefficient");
  if (n_intervals != beta.size || (n_intervals && !intervals))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "coefficient_set: the Firth fit has no profile intervals");
  size_t used = 0;
  for (size_t i = 0; i < beta.size; ++i)
    if (intercept || !plot_intercept(names[i]))
      out[used++] = (datamunge_stats_CoefficientEstimateView){names[i], datamunge_cvec_f64_get(beta, i),
          intervals[i].lower.value, intervals[i].upper.value};
  *count = used;
  return DATAMUNGE_OK;
}
