/** @file exponential_smoothing.c
 *  @brief Holt-Winters recursions, initial state and differential-evolution parameter search. */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/differential_evolution.h>
#include <datamunge/stats/exponential_smoothing.h>

#include <math.h>
#include <string.h>

typedef datamunge_stats_ExponentialSmoothingOptions Options;

datamunge_stats_ExponentialSmoothingOptions datamunge_stats_ExponentialSmoothingOptions_default(void) {
  Options o;
  o.trend = DATAMUNGE_STATS_TREND_TYPE_NONE;
  o.seasonal = DATAMUNGE_STATS_SEASONAL_TYPE_NONE;
  o.seasonal_period = 0;
  o.alpha = -1.0;
  o.beta = -1.0;
  o.gamma = -1.0;
  o.phi = -1.0;
  o.de_population_size = 40;
  o.de_max_generations = 250;
  o.seed = 42;
  return o;
}

size_t datamunge_stats_exponential_smoothing_season_size(const Options* o) {
  return o->seasonal != DATAMUNGE_STATS_SEASONAL_TYPE_NONE ? o->seasonal_period : 0;
}

/** @brief Level, trend and seasonal state (season has season_size(o) entries). */
typedef struct State {
  double level;
  double trend;
  double* season;
} State;

/** @brief Initial level, trend and normalized season from the first observations. */
static void initial_state(const Options* o, const double* y, size_t n, State* s) {
  s->level = 0.0;
  s->trend = 0.0;
  if (o->seasonal != DATAMUNGE_STATS_SEASONAL_TYPE_NONE) {
    const size_t m = o->seasonal_period;
    double mean1 = 0.0, norm = 0.0;
    size_t i;
    for (i = 0; i < m; ++i) mean1 += y[i];
    mean1 /= (double)m;
    s->level = mean1;
    if (o->trend != DATAMUNGE_STATS_TREND_TYPE_NONE) {
      double mean2 = 0.0;
      for (i = m; i < 2 * m; ++i) mean2 += y[i];
      mean2 /= (double)m;
      s->trend = (mean2 - mean1) / (double)m;
    }
    for (i = 0; i < m; ++i) {
      s->season[i] = (o->seasonal == DATAMUNGE_STATS_SEASONAL_TYPE_ADDITIVE) ? (y[i] - mean1) : (y[i] / mean1);
      norm += s->season[i];
    }
    norm /= (double)m;
    for (i = 0; i < m; ++i) {
      if (o->seasonal == DATAMUNGE_STATS_SEASONAL_TYPE_ADDITIVE)
        s->season[i] -= norm;
      else
        s->season[i] /= norm;
    }
  } else {
    s->level = y[0];
    if (o->trend != DATAMUNGE_STATS_TREND_TYPE_NONE) s->trend = (n > 1) ? (y[1] - y[0]) : 0.0;
  }
}

/** @brief Runs the recursion from @p state (modified) over [warmup, n); returns the SSE. Outputs may be NULL. */
static double run(const Options* o, const double* y, size_t n, size_t warmup, State* state, double a, double b,
                  double g, double p, double* out_fitted, double* out_residuals, double* out_level, double* out_trend,
                  double* out_season) {
  const size_t m = o->seasonal_period;
  double sse = 0.0;
  size_t t;
  for (t = warmup; t < n; ++t) {
    const size_t phase = (m > 0) ? (t % m) : 0;
    const double trend_component = (o->trend == DATAMUNGE_STATS_TREND_TYPE_NONE) ? 0.0
                                   : (o->trend == DATAMUNGE_STATS_TREND_TYPE_ADDITIVE_DAMPED ? p * state->trend
                                                                                              : state->trend);
    const double level_plus_trend = state->level + trend_component;
    double fitted_t, residual_t, new_level, new_trend;
    if (o->seasonal == DATAMUNGE_STATS_SEASONAL_TYPE_NONE)
      fitted_t = level_plus_trend;
    else if (o->seasonal == DATAMUNGE_STATS_SEASONAL_TYPE_ADDITIVE)
      fitted_t = level_plus_trend + state->season[phase];
    else
      fitted_t = level_plus_trend * state->season[phase];
    residual_t = y[t] - fitted_t;
    sse += residual_t * residual_t;
    if (out_fitted) out_fitted[t] = fitted_t;
    if (out_residuals) out_residuals[t] = residual_t;

    if (o->seasonal == DATAMUNGE_STATS_SEASONAL_TYPE_NONE)
      new_level = a * y[t] + (1.0 - a) * level_plus_trend;
    else if (o->seasonal == DATAMUNGE_STATS_SEASONAL_TYPE_ADDITIVE)
      new_level = a * (y[t] - state->season[phase]) + (1.0 - a) * level_plus_trend;
    else
      new_level = a * (y[t] / state->season[phase]) + (1.0 - a) * level_plus_trend;

    new_trend = state->trend;
    if (o->trend == DATAMUNGE_STATS_TREND_TYPE_ADDITIVE)
      new_trend = b * (new_level - state->level) + (1.0 - b) * state->trend;
    else if (o->trend == DATAMUNGE_STATS_TREND_TYPE_ADDITIVE_DAMPED)
      new_trend = b * (new_level - state->level) + (1.0 - b) * p * state->trend;

    if (o->seasonal == DATAMUNGE_STATS_SEASONAL_TYPE_ADDITIVE)
      state->season[phase] = g * (y[t] - new_level) + (1.0 - g) * state->season[phase];
    else if (o->seasonal == DATAMUNGE_STATS_SEASONAL_TYPE_MULTIPLICATIVE)
      state->season[phase] = g * (y[t] / new_level) + (1.0 - g) * state->season[phase];

    state->level = new_level;
    state->trend = new_trend;
    if (out_level) {
      out_level[t] = new_level;
      out_trend[t] = o->trend == DATAMUNGE_STATS_TREND_TYPE_NONE ? 0.0 : new_trend;
      out_season[t] = o->seasonal == DATAMUNGE_STATS_SEASONAL_TYPE_NONE ? 0.0 : state->season[phase];
    }
  }
  return sse;
}

/** @brief Smoothing parameters from pinned options and the free coordinates. */
static void parameters(const Options* o, const double* params, double* a, double* b, double* g, double* p) {
  size_t idx = 0;
  *a = o->alpha >= 0.0 ? o->alpha : params[idx++];
  *b = (o->trend != DATAMUNGE_STATS_TREND_TYPE_NONE) ? (o->beta >= 0.0 ? o->beta : params[idx++]) : 0.0;
  *g = (o->seasonal != DATAMUNGE_STATS_SEASONAL_TYPE_NONE) ? (o->gamma >= 0.0 ? o->gamma : params[idx++]) : 0.0;
  *p = (o->trend == DATAMUNGE_STATS_TREND_TYPE_ADDITIVE_DAMPED) ? (o->phi >= 0.0 ? o->phi : params[idx++]) : 1.0;
}

/** @brief One-step SSE objective state. */
typedef struct Objective {
  const Options* o;
  const double* y;
  size_t n, warmup, m;
  const State* init;
  double* season; /* scratch copy of init->season */
} Objective;

static datamunge_status evaluate(void* self, const double* x, size_t size, double* value) {
  Objective* obj = (Objective*)self;
  State s;
  double a, b, g, p;
  (void)size;
  parameters(obj->o, x, &a, &b, &g, &p);
  s.level = obj->init->level;
  s.trend = obj->init->trend;
  s.season = obj->season;
  if (obj->m) memcpy(obj->season, obj->init->season, obj->m * sizeof(double));
  *value = run(obj->o, obj->y, obj->n, obj->warmup, &s, a, b, g, p, NULL, NULL, NULL, NULL, NULL);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_exponential_smoothing_fit(const Options* o, const double* y, size_t n,
                                                           datamunge_stats_ExponentialSmoothingFit* fit,
                                                           double* fitted, double* residuals, double* level,
                                                           double* trend, double* season, double* final_season) {
  datamunge_stats_ExponentialSmoothingFit f;
  size_t min_required, m, n_free = 0, i, n_used;
  double best[4] = {0.3, 0.3, 0.3, 0.3};
  double *scratch = NULL, k_params;
  State init, state;
  const double two_pi = 6.283185307179586476925286766559;
  memset(&f, 0, sizeof f);
  f.n = n;
  if (o->seasonal != DATAMUNGE_STATS_SEASONAL_TYPE_NONE && o->seasonal_period < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ExponentialSmoothing: seasonal_period must be at least 2 "
                                                       "when seasonal smoothing is enabled");
  f.warmup = (o->seasonal != DATAMUNGE_STATS_SEASONAL_TYPE_NONE) ? o->seasonal_period
                                                                 : (o->trend != DATAMUNGE_STATS_TREND_TYPE_NONE ? 2 : 1);
  min_required = (o->seasonal != DATAMUNGE_STATS_SEASONAL_TYPE_NONE) ? 2 * o->seasonal_period : f.warmup;
  if (n < min_required || n <= f.warmup)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "ExponentialSmoothing: series too short for the requested trend/seasonal configuration");
  m = datamunge_stats_exponential_smoothing_season_size(o);
  scratch = (double*)datamunge_alloc((2 * m + 1) * sizeof(double));
  if (!scratch) return datamunge_error(DATAMUNGE_NO_MEMORY, "ExponentialSmoothing: out of memory");
  init.season = scratch;
  initial_state(o, y, n, &init);

  if (o->alpha < 0.0) ++n_free;
  if (o->trend != DATAMUNGE_STATS_TREND_TYPE_NONE && o->beta < 0.0) ++n_free;
  if (o->seasonal != DATAMUNGE_STATS_SEASONAL_TYPE_NONE && o->gamma < 0.0) ++n_free;
  if (o->trend == DATAMUNGE_STATS_TREND_TYPE_ADDITIVE_DAMPED && o->phi < 0.0) ++n_free;
  f.free_params = n_free;
  if (n_free > 0) {
    const double lower[4] = {1e-4, 1e-4, 1e-4, 1e-4};
    const double upper[4] = {1.0 - 1e-4, 1.0 - 1e-4, 1.0 - 1e-4, 1.0 - 1e-4};
    datamunge_optim_DEOptions de = datamunge_optim_DEOptions_default();
    datamunge_optim_ArbitraryFunction function;
    Objective obj;
    double value = 0;
    datamunge_status status;
    de.population_size = o->de_population_size;
    de.max_generations = o->de_max_generations;
    de.seed = o->seed;
    obj.o = o;
    obj.y = y;
    obj.n = n;
    obj.warmup = f.warmup;
    obj.m = m;
    obj.init = &init;
    obj.season = scratch + m;
    function.self = &obj;
    function.evaluate = evaluate;
    status = datamunge_optim_DifferentialEvolution_optimize(&de, &function, best, n_free, lower, n_free, upper, n_free,
                                                           &value);
    if (status != DATAMUNGE_OK) {
      datamunge_free(scratch);
      return status;
    }
  }
  parameters(o, best, &f.alpha, &f.beta, &f.gamma, &f.phi);

  for (i = 0; i < n; ++i) {
    fitted[i] = i < f.warmup ? y[i] : 0.0;
    residuals[i] = 0.0;
    level[i] = trend[i] = season[i] = NAN;
  }
  state = init;
  state.season = final_season;
  if (m) memcpy(final_season, init.season, m * sizeof(double));
  f.sse = run(o, y, n, f.warmup, &state, f.alpha, f.beta, f.gamma, f.phi, fitted, residuals, level, trend, season);
  datamunge_free(scratch);
  f.final_level = state.level;
  f.final_trend = state.trend;

  n_used = n - f.warmup;
  f.sigma2 = f.sse / (double)n_used;
  f.log_likelihood = -0.5 * (double)n_used * (log(two_pi) + log(f.sigma2) + 1.0);
  k_params = (double)(n_free + 1);
  f.aic = -2.0 * f.log_likelihood + 2.0 * k_params;
  f.bic = -2.0 * f.log_likelihood + log((double)n_used) * k_params;
  *fit = f;
  return DATAMUNGE_OK;
}

void datamunge_stats_exponential_smoothing_forecast(const Options* o, const datamunge_stats_ExponentialSmoothingFit* fit,
                                                    const double* final_season, size_t horizon, double* out) {
  const size_t m = o->seasonal_period;
  double damped_cumulative = 0.0, phi_power = 1.0;
  size_t h;
  for (h = 1; h <= horizon; ++h) {
    double trend_component, level_plus_trend;
    phi_power *= fit->phi;
    damped_cumulative += phi_power;
    trend_component = (o->trend == DATAMUNGE_STATS_TREND_TYPE_NONE)              ? 0.0
                      : (o->trend == DATAMUNGE_STATS_TREND_TYPE_ADDITIVE_DAMPED) ? damped_cumulative * fit->final_trend
                                                                                 : (double)h * fit->final_trend;
    level_plus_trend = fit->final_level + trend_component;
    if (o->seasonal == DATAMUNGE_STATS_SEASONAL_TYPE_NONE) {
      out[h - 1] = level_plus_trend;
    } else {
      const size_t phase = (fit->n + h - 1) % m;
      out[h - 1] = (o->seasonal == DATAMUNGE_STATS_SEASONAL_TYPE_ADDITIVE) ? (level_plus_trend + final_season[phase])
                                                                          : (level_plus_trend * final_season[phase]);
    }
  }
}

datamunge_status datamunge_stats_exponential_smoothing_forecast_standard_errors(
    const Options* o, const datamunge_stats_ExponentialSmoothingFit* fit, size_t horizon, double* out) {
  double beta_star, gamma_star, sum = 0.0, phi_j = 0.0, phi_power = 1.0;
  size_t h;
  if (o->seasonal == DATAMUNGE_STATS_SEASONAL_TYPE_MULTIPLICATIVE)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ExponentialSmoothing::forecast_standard_errors: no closed "
                                                       "form for multiplicative seasonality");
  beta_star = fit->alpha * fit->beta;
  gamma_star = fit->gamma * (1.0 - fit->alpha);
  for (h = 1; h <= horizon; ++h) {
    double c = fit->alpha;
    out[h - 1] = sqrt(fit->sigma2 * (1.0 + sum));
    if (o->trend == DATAMUNGE_STATS_TREND_TYPE_ADDITIVE)
      c += beta_star * (double)h;
    else if (o->trend == DATAMUNGE_STATS_TREND_TYPE_ADDITIVE_DAMPED) {
      phi_power *= fit->phi;
      phi_j += phi_power;
      c += beta_star * phi_j;
    }
    if (o->seasonal == DATAMUNGE_STATS_SEASONAL_TYPE_ADDITIVE && h % o->seasonal_period == 0) c += gamma_star;
    sum += c * c;
  }
  return DATAMUNGE_OK;
}
