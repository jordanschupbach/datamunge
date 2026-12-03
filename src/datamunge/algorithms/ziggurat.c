/** @file ziggurat.c
 *  @brief Ziggurat table construction, sampling, path diagnostics and measurement simulation. */
#include <datamunge/algorithms/ziggurat.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include <math.h>
#include <stdbool.h>

/** @brief An opaque colour. */
static datamunge_plot_RGB rgb(int r, int g, int b) {
  datamunge_plot_RGB c = {r, g, b, 1.0};
  return c;
}

datamunge_status datamunge_algorithms_ziggurat_tables(size_t layers, double* x, double* ratio) {
  if (layers != 128 && layers != 256)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ZigguratNormal: layers must be 128 or 256");
  const size_t n = layers;
  const double r = layers == 128 ? 3.442619855899 : 3.6541528853610088;
  const double v = layers == 128 ? 9.91256303526217e-3 : 0.00492867323399;
  double f = exp(-0.5 * r * r);
  x[0] = v / f;
  x[1] = r;
  x[n] = 0;
  for (size_t i = 2; i < n; ++i) {
    x[i] = sqrt(-2 * log(v / x[i - 1] + f));
    f = exp(-0.5 * x[i] * x[i]);
  }
  for (size_t i = 0; i < n; ++i) ratio[i] = x[i + 1] / x[i];
  return DATAMUNGE_OK;
}

/** @brief Marsaglia-Tsang exponential tail beyond r. */
static datamunge_status tail(const datamunge_algorithms_ZigguratTables* t, datamunge_random_Source* src,
                             bool negative, datamunge_algorithms_ZigguratCounters* counts, double* out) {
  double e, y, u;
  do {
    if (counts) ++counts->tail_trials;
    DATAMUNGE_TRY(datamunge_random_uniform01(src, &u));
    e = -log1p(-u) / t->x[1];
    DATAMUNGE_TRY(datamunge_random_uniform01(src, &u));
    y = -log1p(-u);
  } while (2 * y < e * e);
  *out = negative ? -t->x[1] - e : t->x[1] + e;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_ziggurat_sample(const datamunge_algorithms_ZigguratTables* t,
                                                      datamunge_random_Source* src,
                                                      datamunge_algorithms_ZigguratCounters* counts, double* out) {
  const double* x = t->x;
  for (;;) {
    if (counts) ++counts->proposals;
    double unit;
    uint64_t layer;
    DATAMUNGE_TRY(datamunge_random_uniform01(src, &unit));
    const double u = 2 * unit - 1;
    DATAMUNGE_TRY(datamunge_random_uniform_u64(src, 0, (uint64_t)(t->layers - 1), &layer));
    const size_t i = (size_t)layer;
    if (fabs(u) < t->ratio[i]) {
      if (counts) ++counts->fast;
      *out = u * x[i];
      return DATAMUNGE_OK;
    }
    if (i == 0) {
      if (counts) ++counts->tail;
      return tail(t, src, u < 0, counts, out);
    }
    const double xr = u * x[i];
    const double f0 = exp(-0.5 * (x[i] * x[i] - xr * xr));
    const double f1 = exp(-0.5 * (x[i + 1] * x[i + 1] - xr * xr));
    DATAMUNGE_TRY(datamunge_random_uniform01(src, &unit));
    if (f1 + unit * (f0 - f1) < 1) {
      if (counts) ++counts->wedge;
      *out = xr;
      return DATAMUNGE_OK;
    }
    if (counts) ++counts->rejected;
  }
}

datamunge_status datamunge_algorithms_ziggurat_draw(const datamunge_algorithms_ZigguratTables* t, size_t count,
                                                    uint64_t seed, double mean, double sd, double** out) {
  *out = NULL;
  if (!isfinite(mean) || !isfinite(sd) || sd < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ZigguratNormal::draw: invalid mean or sd");
  if (count == 0) return DATAMUNGE_OK;
  if (count > SIZE_MAX / sizeof(double)) return DATAMUNGE_NO_MEMORY;
  double* values = (double*)datamunge_alloc(count * sizeof(double));
  if (!values) return DATAMUNGE_NO_MEMORY;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, seed);
  datamunge_random_Source src = datamunge_random_MersenneTwister64_source(&engine);
  for (size_t k = 0; k < count; ++k) values[k] = mean;
  if (sd != 0)
    for (size_t k = 0; k < count; ++k) {
      double z = 0;
      const datamunge_status st = datamunge_algorithms_ziggurat_sample(t, &src, NULL, &z);
      if (st != DATAMUNGE_OK) {
        datamunge_free(values);
        return st;
      }
      values[k] += sd * z;
    }
  *out = values;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_ziggurat_table(const datamunge_algorithms_ZigguratTables* t, double* lower, double* upper,
                                         double* area) {
  const double* x = t->x;
  for (size_t i = 0; i < t->layers; ++i) {
    lower[i] = i == 0 ? 0 : exp(-0.5 * x[i] * x[i]);
    upper[i] = exp(-0.5 * x[i + 1] * x[i + 1]);
    area[i] = x[i] * (upper[i] - lower[i]);
  }
}

datamunge_status datamunge_algorithms_ziggurat_plot_envelope(datamunge_plot_PlotBuilder* p,
                                                             const datamunge_algorithms_ZigguratTables* t,
                                                             size_t stride) {
  if (stride == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_envelope: stride must be positive");
  const double* x = t->x;
  {
    const double up = exp(-0.5 * x[1] * x[1]);
    const double px[4] = {0, x[1], x[1], 0}, py[4] = {0, 0, up, up};
    DATAMUNGE_TRY(datamunge_plot_polygon(p, px, 4, py, 4, rgb(180, 180, 180), false));
  }
  for (size_t i = 1; i < t->layers; ++i) {
    if ((i - 1) % stride != 0) continue;
    const double lo = exp(-0.5 * x[i] * x[i]), hi = exp(-0.5 * x[i + 1] * x[i + 1]);
    const double px[4] = {0, x[i], x[i], 0}, py[4] = {lo, lo, hi, hi};
    DATAMUNGE_TRY(datamunge_plot_polygon(p, px, 4, py, 4, rgb(96, 165, 250), false));
  }
  double cx[501], cy[501];
  for (int k = 0; k <= 500; ++k) {
    cx[k] = 4.5 * k / 500;
    cy[k] = exp(-0.5 * cx[k] * cx[k]);
  }
  DATAMUNGE_TRY(datamunge_plot_line(p, cx, 501, cy, 501, datamunge_text_of("exp(-x\xc2\xb2/2)"), rgb(220, 38, 38), 2));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE,
                                        datamunge_text_of("Selected equal-area Ziggurat proposal rectangles")));
  DATAMUNGE_TRY(
      datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("positive standard-normal coordinate")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("unnormalised density")));
  datamunge_plot_PlotSettings_set_size(datamunge_plot_settings(p), 900, 480);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_ziggurat_diagnostics(const datamunge_algorithms_ZigguratTables* t,
                                                           size_t count, uint64_t seed,
                                                           datamunge_algorithms_ZigguratDiagnostics* out) {
  if (count == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "diagnostics: count must be positive");
  datamunge_algorithms_ZigguratCounters c = {0, 0, 0, 0, 0, 0};
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, seed);
  datamunge_random_Source src = datamunge_random_MersenneTwister64_source(&engine);
  for (size_t i = 0; i < count; ++i) {
    double z;
    DATAMUNGE_TRY(datamunge_algorithms_ziggurat_sample(t, &src, &c, &z));
  }
  const size_t n = t->layers;
  const double v = t->x[0] * exp(-0.5 * t->x[1] * t->x[1]);
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) sum = sum + t->ratio[i];
  out->layers = (double)n;
  out->draws = (double)count;
  out->proposals = (double)c.proposals;
  out->fast = (double)c.fast;
  out->wedge = (double)c.wedge;
  out->tail = (double)c.tail;
  out->rejected = (double)c.rejected;
  out->tail_trials = (double)c.tail_trials;
  out->fast_per_proposal = (double)c.fast / (double)c.proposals;
  out->expected_fast_per_proposal = sum / (double)n;
  out->expected_acceptance = sqrt(acos(-1.0) / 2) / ((double)n * v);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_ziggurat_check_draws(size_t count) {
  if (count < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "simulate_measurements: need at least two draws");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_ziggurat_measure(const datamunge_algorithms_ZigguratTables* t,
                                                       datamunge_random_Source* src, double mu, double sd,
                                                       size_t count, datamunge_algorithms_ZigguratMeasurement* out) {
  DATAMUNGE_TRY(datamunge_algorithms_ziggurat_check_draws(count));
  if (!isfinite(mu) || !isfinite(sd) || sd < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "simulate_measurements: invalid mean or standard error");
  double mean = 0, m2 = 0;
  size_t npositive = 0;
  for (size_t j = 0; j < count; ++j) {
    double value = mu;
    if (sd != 0) {
      double z;
      DATAMUNGE_TRY(datamunge_algorithms_ziggurat_sample(t, src, NULL, &z));
      value = mu + sd * z;
    }
    const double delta = value - mean;
    mean += delta / (double)(j + 1);
    m2 += delta * (value - mean);
    npositive += value > 0;
  }
  const double p = sd == 0 ? (mu > 0 ? 1 : 0) : 0.5 * erfc(-mu / (sd * sqrt(2.0)));
  out->mc_mean = mean;
  out->mc_sd = sqrt(m2 / (double)(count - 1));
  out->mc_positive = (double)npositive / (double)count;
  out->normal_positive = p;
  out->mc_positive_se = sqrt(p * (1 - p) / (double)count);
  return DATAMUNGE_OK;
}
