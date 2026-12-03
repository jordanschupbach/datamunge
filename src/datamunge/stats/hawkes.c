/** @file hawkes.c
 *  @brief Hawkes log-likelihood recursion, damped-Newton fit, thinning simulation and
 *         residuals (see hawkes.h).
 */
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/hawkes.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_stats_HawkesParameters params_t;

static datamunge_status check_times(const double* t, size_t n, double end, double* out) {
  for (size_t k = 0; k < n; ++k)
    if (!isfinite(t[k]) || !(t[k] > 0) || (k > 0 && !(t[k] > t[k - 1])))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "hawkes: times must be positive, finite and strictly increasing");
  const double tt = isnan(end) ? (n == 0 ? 0.0 : t[n - 1]) : end;
  if (!(tt > 0) || !isfinite(tt) || (n != 0 && tt < t[n - 1]))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "hawkes: the end time must be positive and not before the last event");
  *out = tt;
  return DATAMUNGE_OK;
}

static datamunge_status check_params(const params_t* p) {
  if (!(p->mu > 0) || !(p->alpha > 0) || !(p->beta > 0) || !isfinite(p->mu) || !isfinite(p->alpha) ||
      !isfinite(p->beta))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hawkes: parameters must be positive and finite");
  return DATAMUNGE_OK;
}

static double value_and_gradient(const double* t, size_t n, double tt, params_t p, double* grad) {
  double ll = -p.mu * tt, a = 0, b = 0, g_mu = -tt, g_alpha = 0, g_beta = 0;
  for (size_t k = 0; k < n; ++k) {
    if (k > 0) {
      const double d = t[k] - t[k - 1], e = exp(-p.beta * d);
      b = e * (b - d * (1 + a)); /* d A_k / d beta */
      a = e * (1 + a);
    }
    const double lambda = p.mu + p.alpha * a;
    ll += log(lambda);
    g_mu += 1 / lambda;
    g_alpha += a / lambda;
    g_beta += p.alpha * b / lambda;
    const double tail = tt - t[k], e = exp(-p.beta * tail);
    ll -= p.alpha / p.beta * (1 - e);
    g_alpha -= (1 - e) / p.beta;
    g_beta += p.alpha / (p.beta * p.beta) * (1 - e) - p.alpha / p.beta * tail * e;
  }
  if (grad) {
    grad[0] = g_mu;
    grad[1] = g_alpha;
    grad[2] = g_beta;
  }
  return ll;
}

typedef struct problem {
  const double* t;
  size_t n;
  double tt;
} problem;

static params_t from_log(const double th[3]) {
  params_t p = {exp(th[0]), exp(th[1]), exp(th[2])};
  return p;
}

static double log_value(const problem* q, const double th[3]) {
  return value_and_gradient(q->t, q->n, q->tt, from_log(th), NULL);
}

/* Gradient with respect to the log parameters (natural == 0) or the parameters themselves. */
static void gradient_at(const problem* q, const double x[3], int natural, double out[3]) {
  double g[3] = {0, 0, 0};
  if (natural) {
    const params_t p = {x[0], x[1], x[2]};
    value_and_gradient(q->t, q->n, q->tt, p, g);
    memcpy(out, g, sizeof g);
    return;
  }
  const params_t p = from_log(x);
  value_and_gradient(q->t, q->n, q->tt, p, g);
  out[0] = g[0] * p.mu;
  out[1] = g[1] * p.alpha;
  out[2] = g[2] * p.beta;
}

static void hessian(const problem* q, int natural, const double x[3], double h[3][3]) {
  for (size_t j = 0; j < 3; ++j) {
    const double step = 1e-5 * (fabs(x[j]) > 1.0 ? fabs(x[j]) : 1.0);
    double up[3], down[3], gu[3], gd[3];
    memcpy(up, x, sizeof up);
    memcpy(down, x, sizeof down);
    up[j] += step;
    down[j] -= step;
    gradient_at(q, up, natural, gu);
    gradient_at(q, down, natural, gd);
    for (size_t i = 0; i < 3; ++i) h[i][j] = (gu[i] - gd[i]) / (2 * step);
  }
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < i; ++j) h[i][j] = h[j][i] = (h[i][j] + h[j][i]) / 2;
}

static bool solve3(const double a_in[3][3], const double b_in[3], double x[3]) {
  double a[3][3], b[3];
  memcpy(a, a_in, sizeof a);
  memcpy(b, b_in, sizeof b);
  for (size_t c = 0; c < 3; ++c) {
    size_t piv = c;
    for (size_t r = c + 1; r < 3; ++r)
      if (fabs(a[r][c]) > fabs(a[piv][c])) piv = r;
    if (fabs(a[piv][c]) < 1e-300) return false;
    double row[3];
    memcpy(row, a[c], sizeof row);
    memcpy(a[c], a[piv], sizeof row);
    memcpy(a[piv], row, sizeof row);
    const double tb = b[c];
    b[c] = b[piv];
    b[piv] = tb;
    for (size_t r = c + 1; r < 3; ++r) {
      const double f = a[r][c] / a[c][c];
      for (size_t k = c; k < 3; ++k) a[r][k] -= f * a[c][k];
      b[r] -= f * b[c];
    }
  }
  for (size_t c = 3; c-- > 0;) {
    double s = b[c];
    for (size_t k = c + 1; k < 3; ++k) s -= a[c][k] * x[k];
    x[c] = s / a[c][c];
  }
  return true;
}

datamunge_status datamunge_stats_hawkes_log_likelihood(const double* times, size_t n,
                                                       const datamunge_stats_HawkesParameters* params, double end_time,
                                                       double* out) {
  DATAMUNGE_TRY(check_params(params));
  double tt = 0;
  DATAMUNGE_TRY(check_times(times, n, end_time, &tt));
  *out = value_and_gradient(times, n, tt, *params, NULL);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_hawkes_fit(const double* times, size_t n_events,
                                            const datamunge_stats_HawkesFitOptions* options,
                                            datamunge_stats_HawkesFit* out) {
  if (n_events < 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hawkes_fit: need at least three events");
  double tt = 0;
  DATAMUNGE_TRY(check_times(times, n_events, options->end_time, &tt));
  const problem q = {times, n_events, tt};
  const double n = (double)n_events;
  datamunge_stats_HawkesFit best;
  memset(&best, 0, sizeof best);
  best.parameters.mu = 1;
  best.parameters.alpha = 0.5;
  best.parameters.beta = 1;
  best.log_likelihood = -INFINITY;
  double best_theta[3] = {0, 0, 0};
  static const double ratios[3] = {0.2, 0.5, 0.8}, scales[3] = {0.3, 1.0, 3.0};
  for (size_t ri = 0; ri < 3; ++ri)
    for (size_t si = 0; si < 3; ++si) {
      const double ratio = ratios[ri], scale = scales[si];
      const double beta = scale * n / tt;
      double th[3] = {log((1 - ratio) * n / tt), log(ratio * beta), log(beta)};
      double cur = log_value(&q, th);
      size_t it = 0;
      bool converged = false;
      for (; it < options->max_iterations; ++it) {
        double g[3];
        gradient_at(&q, th, 0, g);
        if (fabs(g[0]) + fabs(g[1]) + fabs(g[2]) < 1e-8 * (1 + fabs(cur))) {
          converged = true;
          break;
        }
        double h[3][3];
        hessian(&q, 0, th, h);
        /* Damped Newton: solve (-H + tau I) d = g, raising tau until the likelihood increases. */
        bool improved = false;
        for (double tau = 0; tau < 1e12; tau = tau == 0 ? 1e-6 : tau * 10) {
          double a[3][3];
          memcpy(a, h, sizeof a);
          for (size_t i = 0; i < 3; ++i) {
            for (size_t j = 0; j < 3; ++j) a[i][j] = -a[i][j];
            a[i][i] += tau;
          }
          double d[3] = {0, 0, 0};
          if (!solve3((const double(*)[3])a, g, d)) continue;
          const double len = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
          if (len > 2)
            for (size_t i = 0; i < 3; ++i) d[i] *= 2 / len;
          double next[3];
          for (size_t i = 0; i < 3; ++i) next[i] = th[i] + d[i];
          const double val = log_value(&q, next);
          if (isfinite(val) && val >= cur) {
            memcpy(th, next, sizeof th);
            improved = val > cur;
            cur = val;
            break;
          }
        }
        if (!improved) {
          double g2[3];
          gradient_at(&q, th, 0, g2);
          converged = fabs(g2[0]) + fabs(g2[1]) + fabs(g2[2]) < 1e-5 * (1 + fabs(cur));
          break;
        }
      }
      if (cur > best.log_likelihood) {
        best.log_likelihood = cur;
        best.iterations = it;
        best.converged = converged;
        memcpy(best_theta, th, sizeof th);
      }
    }
  best.parameters = from_log(best_theta);
  best.branching_ratio = best.parameters.alpha / best.parameters.beta;
  best.aic = -2 * best.log_likelihood + 6;
  /* Observed information on the natural scale. */
  const double x[3] = {best.parameters.mu, best.parameters.alpha, best.parameters.beta};
  double info[3][3];
  hessian(&q, 1, x, info);
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < 3; ++j) info[i][j] = -info[i][j];
  for (size_t j = 0; j < 3; ++j) {
    double e[3] = {0, 0, 0}, col[3] = {0, 0, 0};
    e[j] = 1;
    best.standard_errors[j] = solve3((const double(*)[3])info, e, col) && col[j] > 0 ? sqrt(col[j]) : NAN;
  }
  *out = best;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_hawkes_simulate(const datamunge_stats_HawkesParameters* params, double end_time,
                                                 uint64_t seed, double** out, size_t* count) {
  *out = NULL;
  *count = 0;
  DATAMUNGE_TRY(check_params(params));
  if (!(end_time > 0) || !isfinite(end_time))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hawkes_simulate: the horizon must be positive and finite");
  datamunge_random_SplitMix64 engine;
  datamunge_random_SplitMix64_seed(&engine, seed);
  datamunge_random_Source rng = datamunge_random_SplitMix64_source(&engine);
  double* times = NULL;
  size_t n = 0, capacity = 0;
  datamunge_status st = DATAMUNGE_OK;
  double t = 0, excitation = 0; /* excitation = sum alpha exp(-beta (t - t_i)) at time t */
  for (;;) {
    const double bound = params->mu + excitation; /* intensity only decays until the next event */
    double u = 0, v = 0;
    if ((st = datamunge_random_uniform01(&rng, &u)) != DATAMUNGE_OK) break;
    const double wait = -log(1 - u) / bound;
    excitation *= exp(-params->beta * wait);
    t += wait;
    if (t > end_time) break;
    if ((st = datamunge_random_uniform01(&rng, &v)) != DATAMUNGE_OK) break;
    if (v * bound <= params->mu + excitation) {
      if (n == capacity) {
        const size_t cap = capacity ? 2 * capacity : 16;
        double* grown = cap > SIZE_MAX / sizeof *times ? NULL : datamunge_realloc(times, cap * sizeof *times);
        if (!grown) {
          st = datamunge_error(DATAMUNGE_NO_MEMORY, "hawkes_simulate: out of memory");
          break;
        }
        times = grown;
        capacity = cap;
      }
      times[n++] = t;
      excitation += params->alpha;
    }
  }
  if (st != DATAMUNGE_OK) {
    datamunge_free(times);
    return st;
  }
  *out = times;
  *count = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_hawkes_residuals(const double* times, size_t n,
                                                  const datamunge_stats_HawkesParameters* params, double* out) {
  DATAMUNGE_TRY(check_params(params));
  double tt = 0;
  DATAMUNGE_TRY(check_times(times, n, NAN, &tt));
  double prev = 0, excitation = 0; /* excitation just after the previous event */
  for (size_t k = 0; k < n; ++k) {
    const double d = times[k] - prev;
    out[k] = params->mu * d + excitation / params->beta * (1 - exp(-params->beta * d));
    excitation = excitation * exp(-params->beta * d) + params->alpha;
    prev = times[k];
  }
  return DATAMUNGE_OK;
}
