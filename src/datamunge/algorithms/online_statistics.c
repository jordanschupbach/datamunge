/** @file online_statistics.c
 *  @brief Checked running moments with long double fallbacks. */
#include <datamunge/algorithms/online_statistics.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static datamunge_status add_count(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "online moments: count geometry");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status finite_double(long double value, double* out) {
  const double rounded = (double)value;
  if (!isfinite(value) || !isfinite(rounded))
    return datamunge_error(DATAMUNGE_OVERFLOW, "online moments: finite-double state/diagnostic required");
  *out = rounded;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_OnlineVariance_add(datamunge_algorithms_OnlineVariance* v, double x,
                                                         datamunge_algorithms_OnlineVarianceUpdate* out) {
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "online variance: finite observation required");
  datamunge_algorithms_OnlineVarianceUpdate u;
  memset(&u, 0, sizeof u);
  u.before = *v;
  u.input = x;
  size_t n = 0;
  DATAMUNGE_TRY(add_count(v->count, 1, &n));
  double delta = x - v->mean, next_mean = v->mean + delta / (double)n, delta2 = x - next_mean,
         increment = delta * delta2, next_m2 = v->m2 + increment;
  u.widened = !isfinite(delta) || !isfinite(next_mean) || !isfinite(delta2) || !isfinite(increment) || !isfinite(next_m2);
  if (u.widened) {
    u.delta = (long double)x - v->mean;
    const long double wide_mean = (long double)v->mean + u.delta / n;
    DATAMUNGE_TRY(finite_double(wide_mean, &next_mean));
    u.delta_after = (long double)x - next_mean;
    u.increment = u.delta * u.delta_after;
    DATAMUNGE_TRY(finite_double((long double)v->m2 + u.increment, &next_m2));
  } else {
    u.delta = delta;
    u.delta_after = delta2;
    u.increment = increment;
  }
  if (next_m2 < 0) return datamunge_error(DATAMUNGE_OVERFLOW, "online variance: negative computed M2");
  u.after.count = n;
  u.after.mean = next_mean;
  u.after.m2 = next_m2;
  *v = u.after;
  if (out) *out = u;
  return DATAMUNGE_OK;
}

double datamunge_algorithms_OnlineVariance_variance(const datamunge_algorithms_OnlineVariance* v) {
  return v->count ? v->m2 / (double)v->count : 0;
}

double datamunge_algorithms_OnlineVariance_sample_variance(const datamunge_algorithms_OnlineVariance* v) {
  return v->count > 1 ? v->m2 / (double)(v->count - 1) : 0;
}

double datamunge_algorithms_OnlineVariance_sample_stddev(const datamunge_algorithms_OnlineVariance* v) {
  return sqrt(datamunge_algorithms_OnlineVariance_sample_variance(v));
}

datamunge_status datamunge_algorithms_OnlineVariance_merge(datamunge_algorithms_OnlineVariance* v,
                                                           const datamunge_algorithms_OnlineVariance* other,
                                                           datamunge_algorithms_OnlineVarianceMerge* out) {
  datamunge_algorithms_OnlineVarianceMerge m;
  memset(&m, 0, sizeof m);
  m.left = *v;
  m.right = *other;
  if (!m.right.count) {
    m.after = m.left;
    if (out) *out = m;
    return DATAMUNGE_OK;
  }
  if (!m.left.count) {
    *v = m.right;
    m.after = *v;
    if (out) *out = m;
    return DATAMUNGE_OK;
  }
  size_t count = 0;
  DATAMUNGE_TRY(add_count(m.left.count, m.right.count, &count));
  const double na = (double)m.left.count, nb = (double)m.right.count, n = na + nb, delta = m.right.mean - m.left.mean;
  double next_mean = m.left.mean + delta * nb / n, correction = delta * delta * na * nb / n,
         next_m2 = m.left.m2 + m.right.m2 + correction;
  m.widened = !isfinite(delta) || !isfinite(next_mean) || !isfinite(correction) || !isfinite(next_m2);
  if (m.widened) {
    m.delta = (long double)m.right.mean - m.left.mean;
    const long double wa = (long double)m.left.count, wb = (long double)m.right.count, wn = wa + wb;
    m.correction = m.delta * m.delta * wa * wb / wn;
    DATAMUNGE_TRY(finite_double((long double)m.left.mean + m.delta * wb / wn, &next_mean));
    DATAMUNGE_TRY(finite_double((long double)m.left.m2 + m.right.m2 + m.correction, &next_m2));
  } else {
    m.delta = delta;
    m.correction = correction;
  }
  if (next_m2 < 0) return datamunge_error(DATAMUNGE_OVERFLOW, "online variance: negative merged M2");
  m.after.count = count;
  m.after.mean = next_mean;
  m.after.m2 = next_m2;
  *v = m.after;
  if (out) *out = m;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_OnlineCovariance_add(datamunge_algorithms_OnlineCovariance* s, double x, double y) {
  if (!isfinite(x) || !isfinite(y))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "online covariance: finite complete pair required");
  size_t count = 0;
  DATAMUNGE_TRY(add_count(s->count, 1, &count));
  datamunge_algorithms_OnlineVariance vx = s->vx, vy = s->vy;
  DATAMUNGE_TRY(datamunge_algorithms_OnlineVariance_add(&vx, x, NULL));
  DATAMUNGE_TRY(datamunge_algorithms_OnlineVariance_add(&vy, y, NULL));
  const double dx = x - s->mean_x, dy = y - s->mean_y;
  double next_x = s->mean_x + dx / (double)count, next_y = s->mean_y + dy / (double)count,
         increment = dx * (y - next_y), next_c = s->c + increment;
  if (!isfinite(dx) || !isfinite(dy) || !isfinite(next_x) || !isfinite(next_y) || !isfinite(increment) ||
      !isfinite(next_c)) {
    const long double wx = (long double)x - s->mean_x, wy = (long double)y - s->mean_y;
    DATAMUNGE_TRY(finite_double((long double)s->mean_x + wx / count, &next_x));
    DATAMUNGE_TRY(finite_double((long double)s->mean_y + wy / count, &next_y));
    DATAMUNGE_TRY(finite_double((long double)s->c + wx * ((long double)y - next_y), &next_c));
  }
  s->count = count;
  s->mean_x = next_x;
  s->mean_y = next_y;
  s->c = next_c;
  s->vx = vx;
  s->vy = vy;
  return DATAMUNGE_OK;
}

double datamunge_algorithms_OnlineCovariance_covariance(const datamunge_algorithms_OnlineCovariance* c) {
  return c->count ? c->c / (double)c->count : 0;
}

double datamunge_algorithms_OnlineCovariance_sample_covariance(const datamunge_algorithms_OnlineCovariance* c) {
  return c->count > 1 ? c->c / (double)(c->count - 1) : 0;
}

double datamunge_algorithms_OnlineCovariance_correlation(const datamunge_algorithms_OnlineCovariance* c) {
  if (c->vx.m2 <= 0 || c->vy.m2 <= 0) return 0;
  return (double)((long double)c->c / sqrtl((long double)c->vx.m2) / sqrtl((long double)c->vy.m2));
}

datamunge_status datamunge_algorithms_online_variance_trace(const double* values, size_t n, size_t max_records,
                                                            datamunge_algorithms_OnlineVarianceTrace* t) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(values[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "online variance trace: complete finite inputs required");
  size_t count = 0;
  DATAMUNGE_TRY(add_count(n, 2, &count));
  if (max_records && count > max_records)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "online variance trace: complete record quota");
  memset(t, 0, sizeof *t);
  t->captured_records = count;
  if (n) {
    t->updates = (datamunge_algorithms_OnlineVarianceUpdate*)datamunge_alloc(n * sizeof *t->updates);
    if (!t->updates) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  datamunge_algorithms_OnlineVariance acc = {0, 0, 0};
  for (size_t i = 0; i < n; ++i) {
    const datamunge_status st = datamunge_algorithms_OnlineVariance_add(&acc, values[i], &t->updates[i]);
    if (st != DATAMUNGE_OK) {
      datamunge_algorithms_OnlineVarianceTrace_free(t);
      return st;
    }
    t->updates_size = i + 1;
  }
  t->final_state = acc;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_OnlineVarianceTrace_free(datamunge_algorithms_OnlineVarianceTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->updates);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_online_variance_demo_data(double base[10000], double x[5000], double y[5000]) {
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, 1);
  datamunge_random_Source src = datamunge_random_MersenneTwister64_source(&engine);
  for (size_t i = 0; i < 10000; ++i) DATAMUNGE_TRY(datamunge_random_normal(&src, &base[i]));
  for (size_t i = 0; i < 5000; ++i) {
    double z;
    DATAMUNGE_TRY(datamunge_random_normal(&src, &x[i]));
    DATAMUNGE_TRY(datamunge_random_normal(&src, &z));
    y[i] = 3 * x[i] + .5 * z;
  }
  return DATAMUNGE_OK;
}

static int cmp_double(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return x < y ? -1 : (y < x ? 1 : 0);
}

datamunge_status datamunge_algorithms_online_variance_offset_study(const double* base, size_t n, const int* exponents,
                                                                   size_t m, size_t max_values,
                                                                   datamunge_algorithms_VarianceOffsetRow* rows) {
  if (n < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "online variance study: at least2 finite observations required");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(base[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "online variance study: complete finite base required");
  if (m > SIZE_MAX / n || (max_values && m * n > max_values))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "online variance study: complete work geometry");
  for (size_t k = 0; k < m; ++k) {
    const double offset = pow(10., exponents[k]);
    if (!isfinite(offset) || offset <= 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "online variance study: finite positive offsets required");
    for (size_t i = 0; i < n; ++i)
      if (!isfinite(base[i] + offset))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "online variance study: complete shifted inputs finite");
  }
  double* data = (double*)datamunge_alloc(n * sizeof(double));
  double* sorted = (double*)datamunge_alloc(n * sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!data || !sorted) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    goto done;
  }
  for (size_t k = 0; k < m; ++k) {
    datamunge_algorithms_VarianceOffsetRow r;
    memset(&r, 0, sizeof r);
    r.exponent = exponents[k];
    r.offset = pow(10., exponents[k]);
    r.count = n;
    double mean = 0, sum = 0, sum2 = 0;
    datamunge_algorithms_OnlineVariance acc = {0, 0, 0};
    for (size_t i = 0; i < n; ++i) {
      data[i] = base[i] + r.offset;
      mean += data[i];
      sum += data[i];
      sum2 += data[i] * data[i];
      if ((st = datamunge_algorithms_OnlineVariance_add(&acc, data[i], NULL)) != DATAMUNGE_OK) goto done;
    }
    memcpy(sorted, data, n * sizeof(double));
    qsort(sorted, n, sizeof(double), cmp_double);
    r.distinct_values = 1;
    for (size_t i = 1; i < n; ++i)
      if (sorted[i - 1] < sorted[i]) ++r.distinct_values;
    mean /= (double)n;
    double ss = 0;
    for (size_t i = 0; i < n; ++i) ss += (data[i] - mean) * (data[i] - mean);
    r.two_pass = ss / (double)(n - 1);
    const double naive_mean = sum / (double)n;
    r.naive = (sum2 - (double)n * naive_mean * naive_mean) / (double)(n - 1);
    r.welford = datamunge_algorithms_OnlineVariance_sample_variance(&acc);
    const long double origin = data[0];
    long double center = 0;
    for (size_t i = 0; i < n; ++i) center += (long double)data[i] - origin;
    center /= n;
    long double wide_ss = 0;
    for (size_t i = 0; i < n; ++i) {
      const long double delta = ((long double)data[i] - origin) - center;
      wide_ss += delta * delta;
    }
    r.wide_reference = wide_ss / (n - 1);
    if (!isfinite(r.two_pass) || !isfinite(r.naive) || !isfinite(r.wide_reference)) {
      st = datamunge_error(DATAMUNGE_OVERFLOW, "online variance study: finite diagnostics required");
      goto done;
    }
    r.double_reference_spread = r.two_pass > 0;
    r.wide_reference_spread = r.wide_reference > 0;
    if (r.double_reference_spread) {
      if ((st = finite_double(fabsl((long double)r.naive - r.two_pass) / r.two_pass, &r.naive_relative_error)) != DATAMUNGE_OK ||
          (st = finite_double(fabsl((long double)r.welford - r.two_pass) / r.two_pass, &r.welford_relative_error)) != DATAMUNGE_OK)
        goto done;
    }
    if (r.wide_reference_spread &&
        (st = finite_double(fabsl((long double)r.welford - r.wide_reference) / r.wide_reference,
                            &r.welford_wide_relative_error)) != DATAMUNGE_OK)
      goto done;
    rows[k] = r;
  }
done:
  datamunge_free(data);
  datamunge_free(sorted);
  return st;
}
