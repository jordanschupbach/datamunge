/** @file diagnostics.c
 *  @brief Effective sample size, split and rank-normalized R-hat, E-BFMI, posterior summaries,
 *         density histograms, WAIC and highest-density intervals. */
#include <datamunge/algorithms/fft.h>
#include <datamunge/base/alloc.h>
#include <datamunge/bayes/diagnostics.h>
#include <datamunge/random/distributions.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/* ------------------------------------------------------------------ helpers */

/** @brief Equal-length chains after validation: row pointers, chain count and chain length. */
typedef struct chain_set {
  const double* const* rows; /**< One pointer per chain. */
  size_t m;                  /**< Number of chains. */
  size_t n;                  /**< Draws per chain. */
} chain_set;

/** @brief Split chains in one owned buffer (2m rows of half the draws). */
typedef struct owned_chains {
  double* data;        /**< Row-major draws. */
  const double** rows; /**< Row pointers into data. */
  size_t m;            /**< Number of rows. */
  size_t n;            /**< Row length. */
} owned_chains;

static datamunge_status out_of_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static void owned_free(owned_chains* c) {
  datamunge_free(c->data);
  datamunge_free((void*)c->rows);
  memset(c, 0, sizeof *c);
}

/** @brief Allocates an m x n owned chain set with row pointers. */
static datamunge_status owned_init(owned_chains* c, size_t m, size_t n) {
  memset(c, 0, sizeof *c);
  if (n && m > SIZE_MAX / n) return out_of_memory();
  c->data = (double*)datamunge_calloc(m * n, sizeof(double));
  c->rows = (const double**)datamunge_calloc(m, sizeof(double*));
  if (!c->data || !c->rows) {
    owned_free(c);
    return out_of_memory();
  }
  c->m = m;
  c->n = n;
  for (size_t i = 0; i < m; ++i) c->rows[i] = c->data + i * n;
  return DATAMUNGE_OK;
}

static chain_set owned_view(const owned_chains* c) {
  chain_set s;
  s.rows = c->rows;
  s.m = c->m;
  s.n = c->n;
  return s;
}

/** @brief Nonempty, equal-length chains with at least @p minimum draws. */
static datamunge_status check_chains(const double* const* chains, const size_t* sizes, size_t count, const char* who,
                                     size_t minimum, chain_set* out) {
  if (count == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: no chains", who);
  const size_t n = sizes[0];
  if (n < minimum)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: chains need at least %zu draws", who, minimum);
  for (size_t c = 0; c < count; ++c)
    if (sizes[c] != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: chains differ in length", who);
  out->rows = chains;
  out->m = count;
  out->n = n;
  return DATAMUNGE_OK;
}

/** @brief Arithmetic mean. */
static double mean_of(const double* x, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; ++i) s += x[i];
  return s / (double)n;
}

/** @brief Within-chain variance W and the pooled estimate var+ for equal-length chains. */
static datamunge_status variance_components(chain_set chains, double* w_out, double* var_plus) {
  const double m = (double)chains.m;
  const double n = (double)chains.n;
  double* means = (double*)datamunge_calloc(chains.m, sizeof(double));
  if (!means) return out_of_memory();
  double w = 0.0;
  for (size_t c = 0; c < chains.m; ++c) {
    const double* x = chains.rows[c];
    const double mu = mean_of(x, chains.n);
    means[c] = mu;
    double ss = 0.0;
    for (size_t i = 0; i < chains.n; ++i) ss += (x[i] - mu) * (x[i] - mu);
    w += ss / (n - 1.0);
  }
  w /= m;
  double b_over_n = 0.0;
  if (chains.m > 1) {
    const double grand = mean_of(means, chains.m);
    for (size_t c = 0; c < chains.m; ++c) b_over_n += (means[c] - grand) * (means[c] - grand);
    b_over_n /= (m - 1.0);
  }
  datamunge_free(means);
  *w_out = w;
  *var_plus = (n - 1.0) / n * w + b_over_n;
  return DATAMUNGE_OK;
}

/** @brief Biased (divide-by-N) autocovariance of one chain at lags 0..N-1. */
static void autocovariance(const double* x, size_t n, double* g) {
  const double mu = mean_of(x, n);
  for (size_t t = 0; t < n; ++t) {
    double s = 0.0;
    for (size_t i = 0; i + t < n; ++i) s += (x[i] - mu) * (x[i + t] - mu);
    g[t] = s / (double)n;
  }
}

/** @brief Stable bottom-up merge sort of doubles by operator<. */
static datamunge_status sort_doubles(double* x, size_t n) {
  if (n < 2) return DATAMUNGE_OK;
  double* tmp = (double*)datamunge_calloc(n, sizeof(double));
  if (!tmp) return out_of_memory();
  double* src = x;
  double* dst = tmp;
  for (size_t width = 1; width < n; width = width > n / 2 ? n : 2 * width) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = n - lo < width ? n : lo + width;
      const size_t hi = n - mid < width ? n : mid + width;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) dst[k++] = src[j] < src[i] ? src[j++] : src[i++];
      while (i < mid) dst[k++] = src[i++];
      while (j < hi) dst[k++] = src[j++];
    }
    double* t = src;
    src = dst;
    dst = t;
  }
  if (src != x) memcpy(x, src, n * sizeof(double));
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}

/** @brief Stable merge sort of @p order (indices into @p keys) by key. */
static datamunge_status sort_indices(size_t* order, size_t n, const long double* keys) {
  if (n < 2) return DATAMUNGE_OK;
  size_t* tmp = (size_t*)datamunge_calloc(n, sizeof(size_t));
  if (!tmp) return out_of_memory();
  size_t* src = order;
  size_t* dst = tmp;
  for (size_t width = 1; width < n; width = width > n / 2 ? n : 2 * width) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = n - lo < width ? n : lo + width;
      const size_t hi = n - mid < width ? n : mid + width;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) dst[k++] = keys[src[j]] < keys[src[i]] ? src[j++] : src[i++];
      while (i < mid) dst[k++] = src[i++];
      while (j < hi) dst[k++] = src[j++];
    }
    size_t* t = src;
    src = dst;
    dst = t;
  }
  if (src != order) memcpy(order, src, n * sizeof(size_t));
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}

/** @brief Floating-point midpoint following P0811R3 (exact halving, no overflow). */
static double midpoint_f64(double a, double b) {
  const double lo = DBL_MIN * 2;
  const double hi = DBL_MAX / 2;
  if (fabs(a) <= hi && fabs(b) <= hi) return (a + b) / 2;
  if (fabs(a) < lo) return a + b / 2;
  if (fabs(b) < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief Linear interpolation following P0811R3 (exact at the ends, monotone in t). */
static double lerp_f64(double a, double b, double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const double x = a + t * (b - a);
  if ((t > 1) == (b > a)) return b < x ? x : b;
  return x < b ? x : b;
}

/** @brief Splits each chain in half, omitting the middle draw of odd-length chains. */
static datamunge_status split_chains(chain_set chains, owned_chains* out) {
  const size_t half = chains.n / 2;
  if (chains.m > SIZE_MAX / 2) return out_of_memory();
  DATAMUNGE_TRY(owned_init(out, 2 * chains.m, half));
  for (size_t c = 0; c < chains.m; ++c) {
    const double* x = chains.rows[c];
    if (half) {
      memcpy(out->data + (2 * c) * half, x, half * sizeof(double));
      memcpy(out->data + (2 * c + 1) * half, x + (chains.n - half), half * sizeof(double));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Validates chains (with finite draws) and returns the sorted pooled draws. */
static datamunge_status sorted_finite_draws(const double* const* chains, const size_t* sizes, size_t count,
                                            const char* who, size_t minimum, chain_set* set, double** pooled_out) {
  *pooled_out = NULL;
  DATAMUNGE_TRY(check_chains(chains, sizes, count, who, minimum, set));
  for (size_t c = 0; c < set->m; ++c)
    for (size_t i = 0; i < set->n; ++i)
      if (!isfinite(set->rows[c][i]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: draws must be finite", who);
  if (set->n && set->m > SIZE_MAX / set->n) return out_of_memory();
  double* pooled = (double*)datamunge_calloc(set->m * set->n, sizeof(double));
  if (!pooled) return out_of_memory();
  for (size_t c = 0; c < set->m; ++c) memcpy(pooled + c * set->n, set->rows[c], set->n * sizeof(double));
  const datamunge_status s = sort_doubles(pooled, set->m * set->n);
  if (s != DATAMUNGE_OK) {
    datamunge_free(pooled);
    return s;
  }
  *pooled_out = pooled;
  return DATAMUNGE_OK;
}

/** @brief Normalizes retained ranks to Blom normal scores, optionally folding before ranking. */
static datamunge_status rank_scores(const owned_chains* split, const double* fold_center, owned_chains* out) {
  const size_t n = split->n;
  const size_t total = split->m * n;
  DATAMUNGE_TRY(owned_init(out, split->m, n));
  long double* values = (long double*)datamunge_calloc(total, sizeof(long double));
  size_t* order = (size_t*)datamunge_calloc(total, sizeof(size_t));
  datamunge_status s = DATAMUNGE_OK;
  if (!values || !order) {
    s = out_of_memory();
    goto done;
  }
  for (size_t i = 0; i < total; ++i) {
    const long double draw = split->data[i];
    /* Half the distance preserves its order and avoids overflow on platforms where long
       double has the same exponent range as double. Keep both operands materialized for TinyCC. */
    if (fold_center) {
      const long double half_draw = draw / 2.0L;
      const long double half_center = (long double)*fold_center / 2.0L;
      values[i] = fabsl(half_draw - half_center);
    } else {
      values[i] = draw;
    }
    order[i] = i;
  }
  /* (value, position) keys are distinct, so a stable sort by value gives the unique order. */
  s = sort_indices(order, total, values);
  if (s != DATAMUNGE_OK) goto done;
  for (size_t first = 0, last = 0; first < total; first = last) {
    last = first + 1;
    while (last < total && values[order[last]] == values[order[first]]) ++last;
    const double rank = midpoint_f64((double)(first + 1), (double)last);
    const double reflection = (double)total + 1.0 - rank;
    const double probability = ((reflection < rank ? reflection : rank) - 0.375) / ((double)total + 0.25);
    double score = 0.0;
    s = datamunge_random_normal_quantile(probability, 0.0, 1.0, &score);
    if (s != DATAMUNGE_OK) goto done;
    double density = 0.0;
    s = datamunge_random_normal_pdf(score, 0.0, 1.0, &density);
    if (s != DATAMUNGE_OK) goto done;
    /* Refine the approximate inverse in the lower tail, using erfc to avoid cancellation. */
    score -= (0.5 * erfc(-score / 1.41421356237309504880) - probability) / density;
    if (rank > reflection) score = -score;
    for (size_t i = first; i < last; ++i) out->data[order[i]] = score;
  }
done:
  datamunge_free(values);
  datamunge_free(order);
  if (s != DATAMUNGE_OK) owned_free(out);
  return s;
}

/** @brief Biased autocovariances of bounded scores, using zero-padded FFT for long chains. */
static datamunge_status score_autocovariance(const double* scores, size_t n, double* covariance) {
  if (n < 64) {
    autocovariance(scores, n, covariance);
    return DATAMUNGE_OK;
  }
  const size_t max_power = (SIZE_MAX >> 1) + 1;
  if (n > max_power / 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "effective sample size: FFT padding exceeds size limit");
  size_t size = 1;
  while (size < 2 * n) size <<= 1;
  datamunge_algorithms_c128* centered =
      (datamunge_algorithms_c128*)datamunge_calloc(size, sizeof(datamunge_algorithms_c128));
  if (!centered) return out_of_memory();
  const double mu = mean_of(scores, n);
  for (size_t i = 0; i < n; ++i) centered[i].re = scores[i] - mu;
  datamunge_status s = datamunge_algorithms_fft(centered, size, false);
  if (s == DATAMUNGE_OK) {
    for (size_t k = 0; k < size; ++k) {
      const double x = centered[k].re;
      const double y = centered[k].im;
      centered[k].re = x * x + y * y;
      centered[k].im = 0.0;
    }
    s = datamunge_algorithms_fft(centered, size, true);
  }
  if (s == DATAMUNGE_OK)
    for (size_t lag = 0; lag < n; ++lag) covariance[lag] = centered[lag].re / (double)n;
  datamunge_free(centered);
  return s;
}

/** @brief Split-chain ESS using monotone positive pairs and the final even-lag adjustment. */
static datamunge_status split_score_ess(chain_set scores, double* out) {
  double w, var_plus;
  DATAMUNGE_TRY(variance_components(scores, &w, &var_plus));
  if (var_plus == 0) {
    *out = NAN;
    return DATAMUNGE_OK;
  }
  const size_t n = scores.n;
  double* mean_covariance = (double*)datamunge_calloc(n, sizeof(double));
  double* covariance = (double*)datamunge_calloc(n, sizeof(double));
  if (!mean_covariance || !covariance) {
    datamunge_free(mean_covariance);
    datamunge_free(covariance);
    return out_of_memory();
  }
  for (size_t c = 0; c < scores.m; ++c) {
    const datamunge_status s = score_autocovariance(scores.rows[c], n, covariance);
    if (s != DATAMUNGE_OK) {
      datamunge_free(mean_covariance);
      datamunge_free(covariance);
      return s;
    }
    for (size_t lag = 0; lag < n; ++lag) mean_covariance[lag] += covariance[lag] / (double)scores.m;
  }
#define RHO(lag) ((lag) == 0 ? 1.0 : 1.0 - (w - mean_covariance[lag]) / var_plus)
  double tau = -1;
  double previous = INFINITY;
  size_t lag = 0;
  for (; lag + 5 < n; lag += 2) {
    const double pair = RHO(lag) + RHO(lag + 1);
    if (pair <= 0) break;
    previous = pair < previous ? pair : previous;
    tau += 2 * previous;
  }
  const double last = RHO(lag);
  tau += 0.0 < last ? last : 0.0;
#undef RHO
  datamunge_free(mean_covariance);
  datamunge_free(covariance);
  const double draws = (double)scores.m * (double)n;
  const double floor_tau = 1.0 / log10(draws);
  *out = draws / (tau < floor_tau ? floor_tau : tau);
  return DATAMUNGE_OK;
}

/** @brief ESS of an inclusive pooled tail-quantile indicator in retained draws. */
static datamunge_status tail_score_ess(const owned_chains* split, const double* sorted, size_t size,
                                       double probability, bool upper_tail, double* out) {
  const double position = (double)(size - 1) * probability;
  const size_t lo = (size_t)floor(position);
  const size_t hi = size - 1 < lo + 1 ? size - 1 : lo + 1;
  const double threshold = lerp_f64(sorted[lo], sorted[hi], position - (double)lo);
  owned_chains ind;
  DATAMUNGE_TRY(owned_init(&ind, split->m, split->n));
  for (size_t i = 0; i < split->m * split->n; ++i) {
    const double draw = split->data[i];
    ind.data[i] = upper_tail ? draw >= threshold : draw <= threshold;
  }
  const datamunge_status s = split_score_ess(owned_view(&ind), out);
  owned_free(&ind);
  return s;
}

/** @brief Geyer ESS of validated equal-length chains. */
static datamunge_status ess_of(chain_set chains, double* out) {
  const size_t m = chains.m;
  const size_t n = chains.n;
  double w = 0.0, var_plus = 0.0;
  DATAMUNGE_TRY(variance_components(chains, &w, &var_plus));
  if (!(var_plus > 0.0)) {
    *out = (double)(m * n);
    return DATAMUNGE_OK;
  }
  double* mean_acov = (double*)datamunge_calloc(n, sizeof(double));
  double* g = (double*)datamunge_calloc(n, sizeof(double));
  if (!mean_acov || !g) {
    datamunge_free(mean_acov);
    datamunge_free(g);
    return out_of_memory();
  }
  for (size_t c = 0; c < m; ++c) {
    autocovariance(chains.rows[c], n, g);
    for (size_t t = 0; t < n; ++t) mean_acov[t] += g[t] / (double)m;
  }
#define RHO(t) (1.0 - (w - mean_acov[t]) / var_plus)
  /* Geyer's initial positive sequence of pair sums, made monotone. */
  double sum_pairs = 0.0;
  double prev = INFINITY;
  for (size_t t = 0; t + 1 < n; t += 2) {
    double pair = (t == 0 ? 1.0 : RHO(t)) + RHO(t + 1);
    if (!(pair > 0.0)) break;
    pair = prev < pair ? prev : pair;
    prev = pair;
    sum_pairs += pair;
  }
#undef RHO
  datamunge_free(mean_acov);
  datamunge_free(g);
  const double a = -1.0 + 2.0 * sum_pairs;
  const double b = 1.0 / log10((double)(m * n));
  const double tau = a < b ? b : a;
  *out = (double)(m * n) / tau;
  return DATAMUNGE_OK;
}

/** @brief Split R-hat of validated chains. */
static datamunge_status split_rhat_of(chain_set chains, double* out) {
  owned_chains split;
  DATAMUNGE_TRY(split_chains(chains, &split));
  double w = 0.0, var_plus = 0.0;
  const datamunge_status s = variance_components(owned_view(&split), &w, &var_plus);
  owned_free(&split);
  if (s != DATAMUNGE_OK) return s;
  *out = !(w > 0.0) ? 1.0 : sqrt(var_plus / w);
  return DATAMUNGE_OK;
}

/** @brief R-hat of normal scores: infinity/NaN when every chain is constant. */
static datamunge_status score_rhat(const owned_chains* scores, double* out) {
  double w, var_plus;
  DATAMUNGE_TRY(variance_components(owned_view(scores), &w, &var_plus));
  bool all_constant = true;
  for (size_t c = 0; c < scores->m && all_constant; ++c) {
    const double* x = scores->rows[c];
    for (size_t i = 0; i + 1 < scores->n; ++i)
      if (x[i] != x[i + 1]) {
        all_constant = false;
        break;
      }
  }
  if (all_constant)
    *out = var_plus > 0 ? INFINITY : NAN;
  else
    *out = sqrt(var_plus / w);
  return DATAMUNGE_OK;
}

/** @brief Linearly interpolated (type 7) quantile p of already sorted values. */
static double pooled_quantile(const double* sorted, size_t size, double p) {
  const double pos = p * (double)(size - 1);
  const size_t i = (size_t)pos;
  return i + 1 < size ? sorted[i] + (pos - (double)i) * (sorted[i + 1] - sorted[i]) : sorted[i];
}

/** @brief ESS, over split chains, of the indicator that a draw lies in (lo, hi] (at most hi when !has_lo). */
static datamunge_status indicator_ess(chain_set chains, double lo, double hi, bool has_lo, double* out) {
  owned_chains split;
  DATAMUNGE_TRY(split_chains(chains, &split));
  for (size_t i = 0; i < split.m * split.n; ++i) {
    const double v = split.data[i];
    split.data[i] = (v <= hi && (!has_lo || v > lo)) ? 1.0 : 0.0;
  }
  /* The split chains are nonempty and equal-length; only the draw minimum can fail. */
  datamunge_status s = split.n < 4 ? datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                                                     "effective_sample_size: chains need at least 4 draws")
                                   : ess_of(owned_view(&split), out);
  owned_free(&split);
  return s;
}

/* ------------------------------------------------------------------ public API */

datamunge_status datamunge_bayes_draws_of(const double* const* samples, const size_t* sizes, size_t count,
                                          size_t index, double* out) {
  for (size_t r = 0; r < count; ++r) {
    if (index >= sizes[r])
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE,
                             "vector::_M_range_check: __n (which is %zu) >= this->size() (which is %zu)", index,
                             sizes[r]);
    out[r] = samples[r][index];
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_draws_mean(const double* const* samples, const size_t* sizes, size_t count,
                                            double* out) {
  if (count == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "draws_mean: no draws");
  const size_t d = sizes[0];
  for (size_t j = 0; j < d; ++j) out[j] = 0.0;
  for (size_t r = 0; r < count; ++r) {
    if (sizes[r] != d) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "draws_mean: ragged draws");
    for (size_t j = 0; j < d; ++j) out[j] += samples[r][j];
  }
  for (size_t j = 0; j < d; ++j) out[j] /= (double)count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_draws_covariance(const double* const* samples, const size_t* sizes, size_t count,
                                                  double** out, size_t* dimension) {
  *out = NULL;
  *dimension = 0;
  if (count < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "draws_covariance: need at least 2 draws");
  const size_t d = sizes[0];
  double* m = (double*)datamunge_calloc(d, sizeof(double));
  if (!m) return out_of_memory();
  datamunge_status s = datamunge_bayes_draws_mean(samples, sizes, count, m);
  if (s != DATAMUNGE_OK) {
    datamunge_free(m);
    return s;
  }
  double* c = NULL;
  if (d && d > SIZE_MAX / d) {
    datamunge_free(m);
    return out_of_memory();
  }
  c = (double*)datamunge_calloc(d * d, sizeof(double));
  if (!c) {
    datamunge_free(m);
    return out_of_memory();
  }
  for (size_t r = 0; r < count; ++r) {
    const double* row = samples[r];
    for (size_t i = 0; i < d; ++i)
      for (size_t j = 0; j < d; ++j) c[i * d + j] += (row[i] - m[i]) * (row[j] - m[j]);
  }
  for (size_t k = 0; k < d * d; ++k) c[k] /= (double)(count - 1);
  datamunge_free(m);
  *out = c;
  *dimension = d;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_effective_sample_size(const double* const* chains, const size_t* sizes,
                                                       size_t count, double* out) {
  chain_set set;
  DATAMUNGE_TRY(check_chains(chains, sizes, count, "effective_sample_size", 4, &set));
  return ess_of(set, out);
}

datamunge_status datamunge_bayes_split_rhat(const double* const* chains, const size_t* sizes, size_t count,
                                            double* out) {
  chain_set set;
  DATAMUNGE_TRY(check_chains(chains, sizes, count, "split_rhat", 4, &set));
  return split_rhat_of(set, out);
}

datamunge_status datamunge_bayes_rank_normalized_rhat(const double* const* chains, const size_t* sizes,
                                                      size_t count, datamunge_bayes_RankNormalizedRhat* out) {
  chain_set set;
  double* pooled = NULL;
  DATAMUNGE_TRY(sorted_finite_draws(chains, sizes, count, "rank_normalized_rhat", 4, &set, &pooled));
  const size_t size = set.m * set.n;
  const double median = midpoint_f64(pooled[(size - 1) / 2], pooled[size / 2]);
  datamunge_free(pooled);
  owned_chains split, scores;
  DATAMUNGE_TRY(split_chains(set, &split));
  double rank = 0.0, folded = 0.0;
  datamunge_status s = rank_scores(&split, NULL, &scores);
  if (s == DATAMUNGE_OK) {
    s = score_rhat(&scores, &rank);
    owned_free(&scores);
  }
  if (s == DATAMUNGE_OK) s = rank_scores(&split, &median, &scores);
  if (s == DATAMUNGE_OK) {
    s = score_rhat(&scores, &folded);
    owned_free(&scores);
  }
  owned_free(&split);
  if (s != DATAMUNGE_OK) return s;
  out->rank_normalized = rank;
  out->folded = folded;
  out->maximum = isnan(rank) || isnan(folded) ? NAN : (rank < folded ? folded : rank);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_bulk_tail_effective_sample_size(const double* const* chains, const size_t* sizes,
                                                                  size_t count, double tail_probability,
                                                                  datamunge_bayes_BulkTailEffectiveSampleSize* out) {
  if (!(tail_probability > 0 && tail_probability < 0.5))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "bulk_tail_effective_sample_size: tail probability must be in (0, 0.5)");
  chain_set set;
  double* pooled = NULL;
  DATAMUNGE_TRY(sorted_finite_draws(chains, sizes, count, "bulk_tail_effective_sample_size", 6, &set, &pooled));
  const size_t size = set.m * set.n;
  owned_chains split, scores;
  datamunge_status s = split_chains(set, &split);
  if (s != DATAMUNGE_OK) {
    datamunge_free(pooled);
    return s;
  }
  double bulk = 0.0, lower = 0.0, upper = 0.0;
  s = rank_scores(&split, NULL, &scores);
  if (s == DATAMUNGE_OK) {
    s = split_score_ess(owned_view(&scores), &bulk);
    owned_free(&scores);
  }
  if (s == DATAMUNGE_OK) s = tail_score_ess(&split, pooled, size, tail_probability, false, &lower);
  if (s == DATAMUNGE_OK) s = tail_score_ess(&split, pooled, size, 1.0 - tail_probability, true, &upper);
  owned_free(&split);
  datamunge_free(pooled);
  if (s != DATAMUNGE_OK) return s;
  out->bulk = bulk;
  out->lower_tail = lower;
  out->upper_tail = upper;
  out->tail = isnan(lower) || isnan(upper) ? NAN : (upper < lower ? upper : lower);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_energy_bfmi(const double* energy, size_t n, double* out) {
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "energy_bfmi: need at least 2 energies");
  const double mu = mean_of(energy, n);
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < n; ++i) {
    den += (energy[i] - mu) * (energy[i] - mu);
    if (i > 0) num += (energy[i] - energy[i - 1]) * (energy[i] - energy[i - 1]);
  }
  if (!(den > 0.0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "energy_bfmi: energy is constant");
  *out = num / den;
  return DATAMUNGE_OK;
}

/** @brief Linearly interpolated quantile (R type 7) of sorted values. */
static double type7_quantile(const double* x, size_t size, double p) {
  const double h = ((double)size - 1.0) * p;
  const size_t lo = (size_t)floor(h);
  const size_t hi = size - 1 < lo + 1 ? size - 1 : lo + 1;
  return x[lo] + (h - (double)lo) * (x[hi] - x[lo]);
}

datamunge_status datamunge_bayes_summarize_draws(const double* const* chains, const size_t* sizes, size_t count,
                                                 datamunge_bayes_PosteriorSummary* out) {
  chain_set set = {0};
  DATAMUNGE_TRY(check_chains(chains, sizes, count, "summarize_draws", 4, &set));
  const size_t size = set.m * set.n;
  if (set.n && set.m > SIZE_MAX / set.n) return out_of_memory();
  double* pooled = (double*)datamunge_calloc(size, sizeof(double));
  if (!pooled) return out_of_memory();
  for (size_t c = 0; c < set.m; ++c) memcpy(pooled + c * set.n, set.rows[c], set.n * sizeof(double));
  datamunge_bayes_PosteriorSummary s;
  memset(&s, 0, sizeof s);
  s.mean = mean_of(pooled, size);
  double ss = 0.0;
  for (size_t i = 0; i < size; ++i) ss += (pooled[i] - s.mean) * (pooled[i] - s.mean);
  s.sd = sqrt(ss / ((double)size - 1.0));
  datamunge_status st = sort_doubles(pooled, size);
  if (st != DATAMUNGE_OK) {
    datamunge_free(pooled);
    return st;
  }
  s.q05 = type7_quantile(pooled, size, 0.05);
  s.q50 = type7_quantile(pooled, size, 0.50);
  s.q95 = type7_quantile(pooled, size, 0.95);
  datamunge_free(pooled);
  DATAMUNGE_TRY(datamunge_bayes_effective_sample_size(chains, sizes, count, &s.ess));
  DATAMUNGE_TRY(datamunge_bayes_split_rhat(chains, sizes, count, &s.rhat));
  s.mcse = s.sd / sqrt(s.ess);
  *out = s;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_posterior_histogram(const double* draws, size_t n, double lo, double hi,
                                                     size_t bins, datamunge_bayes_DensityHistogram* out) {
  memset(out, 0, sizeof *out);
  if (n == 0 || !(hi > lo) || bins == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "posterior_histogram: need draws, hi > lo and bins >= 1");
  const double width = (hi - lo) / (double)bins;
  if (bins > (size_t)PTRDIFF_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  double* density = (double*)datamunge_calloc(bins, sizeof(double));
  double* centers = (double*)datamunge_calloc(bins, sizeof(double));
  if (!density || !centers) {
    datamunge_free(density);
    datamunge_free(centers);
    return out_of_memory();
  }
  for (size_t i = 0; i < n; ++i) {
    const double v = draws[i];
    if (!(v >= lo && v <= hi)) continue;
    const size_t cell = (size_t)((v - lo) / width);
    const size_t k = cell < bins - 1 ? cell : bins - 1;
    density[k] += 1.0;
  }
  const double scale = 1.0 / ((double)n * width);
  for (size_t k = 0; k < bins; ++k) {
    centers[k] = lo + ((double)k + 0.5) * width;
    density[k] = density[k] * scale;
  }
  out->centers = centers;
  out->density = density;
  out->bins = bins;
  out->width = width;
  return DATAMUNGE_OK;
}

void datamunge_bayes_DensityHistogram_free(datamunge_bayes_DensityHistogram* histogram) {
  if (!histogram) return;
  datamunge_free(histogram->centers);
  datamunge_free(histogram->density);
  memset(histogram, 0, sizeof *histogram);
}

/** @brief Narrows a long double score to double, or reports overflow. */
static datamunge_status as_score(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "waic: score exceeds double range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_waic(const double* const* log_likelihood, const size_t* sizes, size_t draws_count,
                                      datamunge_bayes_WaicResult* out) {
  memset(out, 0, sizeof *out);
  if (draws_count < 2 || sizes[0] == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "waic: need at least two draws and one observation");
  const size_t d = sizes[0];
  double* maxima = (double*)datamunge_calloc(d, sizeof(double));
  if (!maxima) return out_of_memory();
  memcpy(maxima, log_likelihood[0], d * sizeof(double));
  datamunge_status s = DATAMUNGE_OK;
  datamunge_bayes_WaicPoint* points = NULL;
  for (size_t r = 0; r < draws_count && s == DATAMUNGE_OK; ++r) {
    if (sizes[r] != d) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "waic: log likelihood rows must have equal length");
      break;
    }
    const double* draw = log_likelihood[r];
    for (size_t col = 0; col < d; ++col) {
      if (!isfinite(draw[col])) {
        s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "waic: log likelihoods must be finite");
        break;
      }
      maxima[col] = maxima[col] < draw[col] ? draw[col] : maxima[col];
    }
  }
  if (s != DATAMUNGE_OK) goto fail;
  points = (datamunge_bayes_WaicPoint*)datamunge_calloc(d, sizeof(datamunge_bayes_WaicPoint));
  if (!points) {
    s = out_of_memory();
    goto fail;
  }
  {
    long double total_lpd = 0.0L;
    long double total_penalty = 0.0L;
    long double total_elpd = 0.0L;
    const long double draws = (long double)draws_count;
    for (size_t col = 0; col < d; ++col) {
      const long double maximum = maxima[col];
      long double exp_sum = 0.0L;
      long double mean = 0.0L;
      long double sum_squared_deviations = 0.0L;
      long double count = 0.0L;
      for (size_t r = 0; r < draws_count; ++r) {
        const long double shifted = (long double)log_likelihood[r][col] - maximum;
        exp_sum += expl(shifted);
        const long double delta = shifted - mean;
        mean += delta / ++count;
        sum_squared_deviations += delta * (shifted - mean);
      }
      const long double lpd = maximum + logl(exp_sum / draws);
      const long double penalty = sum_squared_deviations / (draws - 1.0L);
      const long double elpd = lpd - penalty;
      if ((s = as_score(lpd, &points[col].log_predictive_density)) != DATAMUNGE_OK) goto fail;
      if ((s = as_score(penalty, &points[col].effective_parameters)) != DATAMUNGE_OK) goto fail;
      if ((s = as_score(elpd, &points[col].elpd)) != DATAMUNGE_OK) goto fail;
      total_lpd += lpd;
      total_penalty += penalty;
      total_elpd += elpd;
    }
    if ((s = as_score(total_lpd, &out->log_predictive_density)) != DATAMUNGE_OK) goto fail;
    if ((s = as_score(total_penalty, &out->effective_parameters)) != DATAMUNGE_OK) goto fail;
    if ((s = as_score(total_elpd, &out->elpd)) != DATAMUNGE_OK) goto fail;
    if ((s = as_score(-2.0L * total_elpd, &out->waic)) != DATAMUNGE_OK) goto fail;
  }
  datamunge_free(maxima);
  out->pointwise = points;
  out->pointwise_size = d;
  return DATAMUNGE_OK;
fail:
  datamunge_free(maxima);
  datamunge_free(points);
  memset(out, 0, sizeof *out);
  return s;
}

void datamunge_bayes_WaicResult_free(datamunge_bayes_WaicResult* result) {
  if (!result) return;
  datamunge_free(result->pointwise);
  memset(result, 0, sizeof *result);
}

datamunge_status datamunge_bayes_highest_density_interval(const double* draws, size_t n, double mass,
                                                          double out[2]) {
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "highest_density_interval: need at least 2 draws");
  if (!(mass > 0 && mass < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "highest_density_interval: mass must be in (0, 1)");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(draws[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "highest_density_interval: draws must be finite");
  double* x = (double*)datamunge_calloc(n, sizeof(double));
  if (!x) return out_of_memory();
  memcpy(x, draws, n * sizeof(double));
  const datamunge_status s = sort_doubles(x, n);
  if (s != DATAMUNGE_OK) {
    datamunge_free(x);
    return s;
  }
  const size_t c = (size_t)ceil(mass * (double)n);
  const size_t at_least_one = 1 < c ? c : 1;
  const size_t k = at_least_one < n ? at_least_one : n;
  size_t best = 0;
  for (size_t i = 1; i + k <= n; ++i)
    if (x[i + k - 1] - x[i] < x[best + k - 1] - x[best]) best = i;
  out[0] = x[best];
  out[1] = x[best + k - 1];
  datamunge_free(x);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_quantile_effective_sample_size(const double* const* chains, const size_t* sizes,
                                                                size_t count, double p, double* out) {
  if (!(p > 0 && p < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "quantile_effective_sample_size: p must be in (0, 1)");
  chain_set set;
  double* pooled = NULL;
  DATAMUNGE_TRY(sorted_finite_draws(chains, sizes, count, "quantile_effective_sample_size", 4, &set, &pooled));
  const double hi = pooled_quantile(pooled, set.m * set.n, p);
  datamunge_free(pooled);
  return indicator_ess(set, 0, hi, false, out);
}

datamunge_status datamunge_bayes_local_effective_sample_size(const double* const* chains, const size_t* sizes,
                                                             size_t count, double p1, double p2, double* out) {
  if (!(p1 >= 0 && p1 < p2 && p2 <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "local_effective_sample_size: need 0 <= p1 < p2 <= 1");
  chain_set set;
  double* pooled = NULL;
  DATAMUNGE_TRY(sorted_finite_draws(chains, sizes, count, "local_effective_sample_size", 4, &set, &pooled));
  const size_t size = set.m * set.n;
  const double hi = p2 >= 1 ? INFINITY : pooled_quantile(pooled, size, p2);
  const double lo = pooled_quantile(pooled, size, p1);
  datamunge_free(pooled);
  return indicator_ess(set, lo, hi, p1 > 0, out);
}
