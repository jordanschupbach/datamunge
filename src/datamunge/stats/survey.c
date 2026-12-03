/** @file survey.c
 *  @brief Weighted totals, linearized ratio residuals, with-replacement, Sen-Yates-Grundy and
 *         Horvitz-Thompson variances, stratified ultimate-cluster variances, and replicate weights
 *         (Hadamard-balanced BRR, Fay, JK1, JKn).
 */
#include <datamunge/stats/survey.h>

#include "../base/u64map.h"

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Allocates @p count elements of @p size bytes (NULL for zero). */
static datamunge_status sv_alloc(size_t count, size_t size, void** out) {
  *out = NULL;
  if (count == 0) return DATAMUNGE_OK;
  if (count > SIZE_MAX / size) return datamunge_error(DATAMUNGE_NO_MEMORY, "survey: out of memory");
  *out = datamunge_alloc(count * size);
  if (!*out) return datamunge_error(DATAMUNGE_NO_MEMORY, "survey: out of memory");
  return DATAMUNGE_OK;
}

/** @brief Zero-filled allocation of @p count doubles. */
static datamunge_status sv_zeros(size_t count, double** out) {
  DATAMUNGE_TRY(sv_alloc(count, sizeof(double), (void**)out));
  for (size_t i = 0; i < count; ++i) (*out)[i] = 0.0;
  return DATAMUNGE_OK;
}

/** @brief With-replacement variance n/(n-1) sum (z - mean)^2 of a sum of z. */
static double sv_with_replacement_variance(const double* z, size_t count) {
  const double n = (double)count;
  double mean = 0;
  for (size_t i = 0; i < count; ++i) mean += z[i] / n;
  double ss = 0;
  for (size_t i = 0; i < count; ++i) ss += (z[i] - mean) * (z[i] - mean);
  return n / (n - 1) * ss;
}

/** @brief An estimate with a normal interval (a negative variance gives a zero standard error). */
static datamunge_stats_SurveyEstimate sv_make_estimate(double value, double variance, double z) {
  datamunge_stats_SurveyEstimate e;
  const double se = sqrt(variance < 0.0 ? 0.0 : variance); /* std::max(variance, 0.0) */
  e.estimate = value;
  e.standard_error = se;
  e.lower = value - z * se;
  e.upper = value + z * se;
  e.variance = variance;
  return e;
}

/** @brief Standard normal quantile at 0.5 + confidence / 2. */
static datamunge_status sv_quantile(double confidence, double* z) {
  return datamunge_random_normal_quantile(.5 + confidence / 2, 0.0, 1.0, z);
}

/** @brief Exact design variance of the estimated total of u from joint inclusion probabilities. */
static datamunge_status sv_joint_variance(const double* u, size_t n, datamunge_cmat_f64 joint,
                                          datamunge_stats_SurveyVariance method, double* out) {
  double* z = NULL;
  DATAMUNGE_TRY(sv_alloc(n, sizeof(double), (void**)&z));
  for (size_t i = 0; i < n; ++i) z[i] = u[i] / datamunge_cmat_f64_get(joint, i, i);
  double v = 0;
  if (method == DATAMUNGE_STATS_SURVEY_VARIANCE_SEN_YATES_GRUNDY) {
    for (size_t i = 0; i < n; ++i)
      for (size_t j = i + 1; j < n; ++j) {
        const double d = z[i] - z[j];
        const double pij = datamunge_cmat_f64_get(joint, i, j);
        v += (datamunge_cmat_f64_get(joint, i, i) * datamunge_cmat_f64_get(joint, j, j) - pij) / pij * d * d;
      }
  } else {
    for (size_t i = 0; i < n; ++i) {
      v += (1 - datamunge_cmat_f64_get(joint, i, i)) * z[i] * z[i];
      for (size_t j = i + 1; j < n; ++j) {
        const double pij = datamunge_cmat_f64_get(joint, i, j);
        v += 2 * (pij - datamunge_cmat_f64_get(joint, i, i) * datamunge_cmat_f64_get(joint, j, j)) / pij * z[i] * z[j];
      }
    }
  }
  datamunge_free(z);
  *out = v;
  return DATAMUNGE_OK;
}

/** @brief Validated design with dense stratum and PSU indices. */
typedef struct sv_Prepared {
  size_t n;                  /**< Units. */
  const double* weights;     /**< Weights. */
  size_t* psu;               /**< Dense PSU index per unit. */
  size_t* psu_stratum;       /**< Stratum index of each PSU. */
  size_t psu_count;          /**< Number of PSUs. */
  double* stratum_fraction;  /**< First-stage sampling fraction per stratum (0 without correction). */
  size_t* stratum_psus;      /**< Sampled PSUs per stratum. */
  size_t strata;             /**< Number of strata. */
  datamunge_stats_LonelyPsu lonely; /**< Lonely-PSU policy. */
  double z;                  /**< Normal quantile for intervals. */
} sv_Prepared;

/** @brief Releases a prepared design. */
static void sv_prepared_free(sv_Prepared* p) {
  datamunge_free(p->psu);
  datamunge_free(p->psu_stratum);
  datamunge_free(p->stratum_fraction);
  datamunge_free(p->stratum_psus);
  memset(p, 0, sizeof *p);
}

/** @brief Validates a design and assigns dense stratum and PSU indices in first-appearance order. */
static datamunge_status sv_prepare(const datamunge_stats_SurveyDesign* d, size_t n, sv_Prepared* p) {
  memset(p, 0, sizeof *p);
  if (n == 0 || d->weight_count != n || (d->strata_count != 0 && d->strata_count != n) ||
      (d->cluster_count != 0 && d->cluster_count != n) ||
      (d->population_psu_count != 0 && d->population_psu_count != n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey: design vectors must have one entry per unit");
  if (!(d->confidence > 0 && d->confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey: confidence must lie in (0, 1)");
  if (d->lonely_psu != DATAMUNGE_STATS_LONELY_PSU_FAIL && d->lonely_psu != DATAMUNGE_STATS_LONELY_PSU_CERTAINTY)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey: unknown lonely-PSU policy");
  if (n > UINT32_MAX) /* stratum indices are packed into 32 bits of the PSU key */
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "survey: too many units");
  p->n = n;
  p->weights = d->weights;
  p->lonely = d->lonely_psu;
  DATAMUNGE_TRY(sv_quantile(d->confidence, &p->z));
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(d->weights[i]) || d->weights[i] <= 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey: weights must be finite and positive");
  const int has_population = d->population_psu_count != 0;
  datamunge_status status = DATAMUNGE_OK;
  double* population = NULL;
  datamunge_u64map stratum_index, psu_index;
  datamunge_u64map_init(&stratum_index);
  datamunge_u64map_init(&psu_index);
  if ((status = sv_alloc(n, sizeof(size_t), (void**)&p->psu)) != DATAMUNGE_OK ||
      (status = sv_alloc(n, sizeof(size_t), (void**)&p->psu_stratum)) != DATAMUNGE_OK ||
      (status = sv_alloc(n, sizeof(size_t), (void**)&p->stratum_psus)) != DATAMUNGE_OK ||
      (status = sv_alloc(n, sizeof(double), (void**)&p->stratum_fraction)) != DATAMUNGE_OK ||
      (status = sv_alloc(n, sizeof(double), (void**)&population)) != DATAMUNGE_OK)
    goto done;
  for (size_t i = 0; i < n; ++i) {
    const int s_label = d->strata_count == 0 ? 0 : d->strata[i];
    size_t s = 0, c = 0;
    int inserted = 0;
    if ((status = datamunge_u64map_emplace(&stratum_index, (uint64_t)(uint32_t)s_label, p->strata, &s, &inserted)) !=
        DATAMUNGE_OK)
      goto done;
    if (inserted) {
      p->stratum_psus[p->strata] = 0;
      population[p->strata] = has_population ? d->population_psus[i] : 0.0;
      ++p->strata;
    }
    if (has_population && d->population_psus[i] != population[s]) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey: population PSU counts must be constant within strata");
      goto done;
    }
    const int c_label = d->cluster_count == 0 ? (int)i : d->clusters[i];
    const uint64_t key = ((uint64_t)s << 32) | (uint64_t)(uint32_t)c_label;
    if ((status = datamunge_u64map_emplace(&psu_index, key, p->psu_count, &c, &inserted)) != DATAMUNGE_OK) goto done;
    if (inserted) {
      p->psu_stratum[p->psu_count++] = s;
      ++p->stratum_psus[s];
    }
    p->psu[i] = c;
  }
  for (size_t s = 0; s < p->strata; ++s) {
    if (!has_population) {
      p->stratum_fraction[s] = 0;
      continue;
    }
    if (!isfinite(population[s]) || population[s] < (double)p->stratum_psus[s]) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey: population PSU counts must be at least the sampled PSUs");
      goto done;
    }
    p->stratum_fraction[s] = (double)p->stratum_psus[s] / population[s];
  }
done:
  datamunge_free(population);
  datamunge_u64map_free(&stratum_index);
  datamunge_u64map_free(&psu_index);
  if (status != DATAMUNGE_OK) sv_prepared_free(p);
  return status;
}

/** @brief Stratified ultimate-cluster variance of the estimated total of linearized values z. */
static datamunge_status sv_linearized_variance(const sv_Prepared* p, const double* z, double* out) {
  double *psu_total = NULL, *mean = NULL, *ss = NULL;
  datamunge_status status = DATAMUNGE_OK;
  if ((status = sv_zeros(p->psu_count, &psu_total)) != DATAMUNGE_OK || (status = sv_zeros(p->strata, &mean)) != DATAMUNGE_OK ||
      (status = sv_zeros(p->strata, &ss)) != DATAMUNGE_OK)
    goto done;
  for (size_t i = 0; i < p->n; ++i) psu_total[p->psu[i]] += z[i];
  for (size_t c = 0; c < p->psu_count; ++c)
    mean[p->psu_stratum[c]] += psu_total[c] / (double)p->stratum_psus[p->psu_stratum[c]];
  for (size_t c = 0; c < p->psu_count; ++c) {
    const double dev = psu_total[c] - mean[p->psu_stratum[c]];
    ss[p->psu_stratum[c]] += dev * dev;
  }
  double v = 0;
  for (size_t s = 0; s < p->strata; ++s) {
    const double nh = (double)p->stratum_psus[s];
    if (p->stratum_psus[s] == 1) {
      if (p->stratum_fraction[s] == 1 || p->lonely == DATAMUNGE_STATS_LONELY_PSU_CERTAINTY) continue;
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey: stratum with a single PSU (set lonely_psu)");
      goto done;
    }
    v += (1 - p->stratum_fraction[s]) * nh / (nh - 1) * ss[s];
  }
  *out = v;
done:
  datamunge_free(psu_total);
  datamunge_free(mean);
  datamunge_free(ss);
  return status;
}

/** @brief Checks a variable and domain and fills domain indicators @p d (one per unit). */
static datamunge_status sv_indicators(size_t n, const double* y, size_t y_size, const bool* domain, size_t domain_size,
                                      double* d) {
  if (y_size != n || (domain_size != 0 && domain_size != n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey: variables and domain must have one entry per unit");
  int any = 0;
  for (size_t i = 0; i < n; ++i) {
    d[i] = 1.0;
    if (domain_size != 0 && !domain[i])
      d[i] = 0;
    else if (!isfinite(y[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey: values in the domain must be finite");
    any = any || d[i] > 0;
  }
  if (!any) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey: the domain is empty");
  return DATAMUNGE_OK;
}

/** @brief Whether p is an odd prime. */
static int sv_odd_prime(size_t p) {
  if (p < 3 || p % 2 == 0) return 0;
  for (size_t d = 3; d * d <= p; d += 2)
    if (p % d == 0) return 0;
  return 1;
}

/** @brief Hadamard matrix of order m (row-major ints) by Sylvester doubling of 1, 2 or a Paley I
 *  order; *out is NULL when the order is not constructible this way. */
static datamunge_status sv_hadamard(size_t m, int** out) {
  *out = NULL;
  size_t base = m;
  while (base % 2 == 0 && base > 2 && !(base % 4 == 0 && sv_odd_prime(base - 1))) base /= 2;
  const int paley = base % 4 == 0 && sv_odd_prime(base - 1);
  if (!(base == 1 || base == 2) && !paley) return DATAMUNGE_OK;
  if (m > SIZE_MAX / m) return datamunge_error(DATAMUNGE_NO_MEMORY, "survey: out of memory");
  int *h = NULL, *chi = NULL;
  DATAMUNGE_TRY(sv_alloc(m * m, sizeof(int), (void**)&h));
  size_t k = base; /* current order, stored with row stride m */
  if (base == 1) {
    h[0] = 1;
  } else if (base == 2) {
    h[0] = 1, h[1] = 1, h[m] = 1, h[m + 1] = -1;
  } else {
    /* Paley I: H = I + S with S = [[0, 1'], [-1, Q]] and Q_ij = chi(j - i) for p = 3 mod 4. */
    const size_t p = base - 1;
    const datamunge_status status = sv_alloc(p, sizeof(int), (void**)&chi);
    if (status != DATAMUNGE_OK) {
      datamunge_free(h);
      return status;
    }
    for (size_t x = 0; x < p; ++x) chi[x] = -1;
    chi[0] = 0;
    for (size_t x = 1; x < p; ++x) chi[(x * x) % p] = 1;
    for (size_t i = 0; i < base; ++i)
      for (size_t j = 0; j < base; ++j) h[i * m + j] = 0;
    for (size_t j = 1; j < base; ++j) {
      h[j] = 1;
      h[j * m] = -1;
    }
    for (size_t i = 0; i < p; ++i)
      for (size_t j = 0; j < p; ++j) h[(i + 1) * m + j + 1] = chi[(j + p - i) % p];
    for (size_t i = 0; i < base; ++i) h[i * m + i] += 1;
    datamunge_free(chi);
  }
  while (k < m) {
    for (size_t i = 0; i < k; ++i)
      for (size_t j = 0; j < k; ++j) {
        const int v = h[i * m + j];
        h[i * m + j + k] = h[(i + k) * m + j] = v;
        h[(i + k) * m + j + k] = -v;
      }
    k *= 2;
  }
  /* Normalize so the first column is all +1, making every other column sum to zero. */
  for (size_t i = 0; i < m; ++i)
    if (h[i * m] < 0)
      for (size_t j = 0; j < m; ++j) h[i * m + j] = -h[i * m + j];
  *out = h;
  return DATAMUNGE_OK;
}

/** @brief Weighted domain ratio (or total when x is NULL) for one set of weights (column @p r of
 *  a strided matrix, or a plain vector with @p w_stride 1). */
static datamunge_status sv_weighted_ratio(const double* w, ptrdiff_t w_stride, size_t n, const double* y,
                                          const double* x, const double* d, double* out) {
  double ty = 0, tx = 0;
  for (size_t i = 0; i < n; ++i)
    if (d[i] > 0) {
      const double wi = w[(ptrdiff_t)i * w_stride];
      ty += wi * y[i];
      if (x) tx += wi * x[i];
    }
  if (!x) {
    *out = ty;
    return DATAMUNGE_OK;
  }
  if (tx == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey: the denominator total is zero in the sample or a replicate");
  *out = ty / tx;
  return DATAMUNGE_OK;
}

/** @brief Replicate-variance estimate of a weighted ratio (or total when x is NULL). */
static datamunge_status sv_replicate_estimate(const datamunge_stats_ReplicateDesignView* design, const double* y,
                                              size_t y_size, const double* x, size_t x_size, const bool* domain,
                                              size_t domain_size, datamunge_stats_SurveyEstimate* out) {
  const size_t n = design->units, R = design->replicate_weights.cols;
  if (n == 0 || design->replicate_weights.rows != n || R == 0 || (design->rscale_count != 0 && design->rscale_count != R))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "survey: replicate weights must have one row per unit and one scale per replicate");
  if (!(design->confidence > 0 && design->confidence < 1) || !isfinite(design->scale) || design->scale <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey: invalid confidence or scale");
  double *d = NULL, *dx = NULL, *rep = NULL;
  datamunge_status status = sv_alloc(n, sizeof(double), (void**)&d);
  if (status == DATAMUNGE_OK) status = sv_indicators(n, y, y_size, domain, domain_size, d);
  if (status == DATAMUNGE_OK && x) {
    status = sv_alloc(n, sizeof(double), (void**)&dx);
    if (status == DATAMUNGE_OK) status = sv_indicators(n, x, x_size, domain, domain_size, dx);
  }
  if (status != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(design->weights[i]) || design->weights[i] < 0) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey: weights must be finite and nonnegative");
      goto done;
    }
  double full = 0;
  if ((status = sv_weighted_ratio(design->weights, 1, n, y, x, d, &full)) != DATAMUNGE_OK) goto done;
  if ((status = sv_alloc(R, sizeof(double), (void**)&rep)) != DATAMUNGE_OK) goto done;
  double mean = 0;
  for (size_t r = 0; r < R; ++r) {
    for (size_t i = 0; i < n; ++i) {
      const double wi = datamunge_cmat_f64_get(design->replicate_weights, i, r);
      if (!isfinite(wi) || wi < 0) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey: replicate weights must be finite and nonnegative");
        goto done;
      }
    }
    const datamunge_cmat_f64 rw = design->replicate_weights;
    if ((status = sv_weighted_ratio(rw.data + (ptrdiff_t)r * rw.col_stride, rw.row_stride, n, y, x, d, &rep[r])) !=
        DATAMUNGE_OK)
      goto done;
    mean += rep[r] / (double)R;
  }
  {
    const double centre = design->mse ? full : mean;
    double v = 0;
    for (size_t r = 0; r < R; ++r)
      v += (design->rscale_count == 0 ? 1.0 : design->rscales[r]) * (rep[r] - centre) * (rep[r] - centre);
    double z = 0;
    if ((status = sv_quantile(design->confidence, &z)) != DATAMUNGE_OK) goto done;
    *out = sv_make_estimate(full, design->scale * v, z);
  }
done:
  datamunge_free(d);
  datamunge_free(dx);
  datamunge_free(rep);
  return status;
}

void datamunge_stats_ReplicateDesign_free(datamunge_stats_ReplicateDesign* design) {
  if (!design) return;
  datamunge_free(design->weights);
  datamunge_free(design->replicate_weights);
  datamunge_free(design->rscales);
  memset(design, 0, sizeof *design);
}

datamunge_status datamunge_stats_make_replicate_design(const datamunge_stats_SurveyDesign* design,
                                                       const datamunge_stats_ReplicateOptions* options,
                                                       datamunge_stats_ReplicateDesign* out) {
  memset(out, 0, sizeof *out);
  sv_Prepared p;
  DATAMUNGE_TRY(sv_prepare(design, design->weight_count, &p));
  datamunge_status status = DATAMUNGE_OK;
  datamunge_stats_ReplicateDesign r;
  memset(&r, 0, sizeof r);
  size_t *member_start = NULL, *member_count = NULL, *members = NULL;
  double* factor = NULL; /* replicates x PSUs */
  int* h = NULL;
  if (options->method == DATAMUNGE_STATS_REPLICATE_FAY && !(options->fay_rho >= 0 && options->fay_rho < 1)) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "make_replicate_design: the Fay factor must lie in [0, 1)");
    goto done;
  }
  const size_t strata = p.strata, psus = p.psu_count;
  /* PSU order within each stratum by first appearance (members of stratum s at member_start[s]). */
  if ((status = sv_alloc(strata, sizeof(size_t), (void**)&member_start)) != DATAMUNGE_OK ||
      (status = sv_alloc(strata, sizeof(size_t), (void**)&member_count)) != DATAMUNGE_OK ||
      (status = sv_alloc(psus, sizeof(size_t), (void**)&members)) != DATAMUNGE_OK)
    goto done;
  for (size_t s = 0; s < strata; ++s) member_count[s] = 0;
  for (size_t c = 0; c < psus; ++c) ++member_count[p.psu_stratum[c]];
  for (size_t s = 0, offset = 0; s < strata; ++s) {
    member_start[s] = offset;
    offset += member_count[s];
    member_count[s] = 0;
  }
  for (size_t c = 0; c < psus; ++c) {
    const size_t s = p.psu_stratum[c];
    members[member_start[s] + member_count[s]++] = c;
  }
  r.mse = options->mse;
  r.confidence = design->confidence;
  size_t replicates = 0;
  switch (options->method) {
  case DATAMUNGE_STATS_REPLICATE_BRR:
  case DATAMUNGE_STATS_REPLICATE_FAY: {
    for (size_t s = 0; s < strata; ++s)
      if (member_count[s] != 2) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                                 "make_replicate_design: BRR and Fay need exactly two PSUs per stratum");
        goto done;
      }
    size_t m = strata + 1;
    for (; !h; ++m)
      if (m <= 2 || m % 4 == 0)
        if ((status = sv_hadamard(m, &h)) != DATAMUNGE_OK) goto done;
    const size_t order = m - 1;
    const double rho = options->method == DATAMUNGE_STATS_REPLICATE_FAY ? options->fay_rho : 0.0;
    if (order > SIZE_MAX / (psus ? psus : 1)) {
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "survey: out of memory");
      goto done;
    }
    if ((status = sv_alloc(order * psus, sizeof(double), (void**)&factor)) != DATAMUNGE_OK) goto done;
    for (size_t row = 0; row < order; ++row) {
      double* f = factor + row * psus;
      for (size_t c = 0; c < psus; ++c) f[c] = 0.0;
      for (size_t s = 0; s < strata; ++s) {
        const int first = h[row * order + s + 1] > 0;
        f[members[member_start[s]]] = first ? 2 - rho : rho;
        f[members[member_start[s] + 1]] = first ? rho : 2 - rho;
      }
    }
    replicates = order;
    const double R = (double)order;
    r.scale = 1 / (R * (1 - rho) * (1 - rho));
    break;
  }
  case DATAMUNGE_STATS_REPLICATE_JK1: {
    if (strata != 1) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "make_replicate_design: JK1 needs an unstratified design");
      goto done;
    }
    const double nn = (double)psus;
    if (psus < 2) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "make_replicate_design: a jackknife needs two PSUs per stratum");
      goto done;
    }
    if (psus > SIZE_MAX / psus) {
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "survey: out of memory");
      goto done;
    }
    if ((status = sv_alloc(psus * psus, sizeof(double), (void**)&factor)) != DATAMUNGE_OK) goto done;
    for (size_t c = 0; c < psus; ++c) {
      double* f = factor + c * psus;
      for (size_t o = 0; o < psus; ++o) f[o] = nn / (nn - 1);
      f[c] = 0;
    }
    replicates = psus;
    r.scale = (nn - 1) / nn * (1 - p.stratum_fraction[0]);
    break;
  }
  case DATAMUNGE_STATS_REPLICATE_JKN: {
    r.scale = 1;
    for (size_t s = 0; s < strata; ++s)
      if (member_count[s] >= 2) replicates += member_count[s];
    /* Replicates are added stratum by stratum; a stratum with fewer than two PSUs stops the loop there. */
    if (psus && replicates > SIZE_MAX / psus) {
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "survey: out of memory");
      goto done;
    }
    if ((status = sv_alloc(replicates * psus, sizeof(double), (void**)&factor)) != DATAMUNGE_OK ||
        (status = sv_alloc(replicates, sizeof(double), (void**)&r.rscales)) != DATAMUNGE_OK)
      goto done;
    size_t row = 0;
    for (size_t s = 0; s < strata; ++s) {
      const double nh = (double)member_count[s];
      if (member_count[s] < 2) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "make_replicate_design: a jackknife needs two PSUs per stratum");
        goto done;
      }
      for (size_t a = 0; a < member_count[s]; ++a) {
        const size_t c = members[member_start[s] + a];
        double* f = factor + row * psus;
        for (size_t o = 0; o < psus; ++o) f[o] = 1.0;
        for (size_t b = 0; b < member_count[s]; ++b) {
          const size_t other = members[member_start[s] + b];
          f[other] = other == c ? 0.0 : nh / (nh - 1);
        }
        r.rscales[row++] = (nh - 1) / nh * (1 - p.stratum_fraction[s]);
      }
    }
    r.rscale_count = replicates;
    break;
  }
  default:
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "make_replicate_design: unknown method");
    goto done;
  }
  r.units = p.n;
  r.replicates = replicates;
  if ((status = sv_alloc(p.n, sizeof(double), (void**)&r.weights)) != DATAMUNGE_OK) goto done;
  memcpy(r.weights, design->weights, p.n * sizeof(double));
  if (replicates > SIZE_MAX / p.n) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "survey: out of memory");
    goto done;
  }
  if ((status = sv_alloc(p.n * replicates, sizeof(double), (void**)&r.replicate_weights)) != DATAMUNGE_OK) goto done;
  for (size_t rep = 0; rep < replicates; ++rep)
    for (size_t i = 0; i < p.n; ++i)
      r.replicate_weights[i * replicates + rep] = design->weights[i] * factor[rep * psus + p.psu[i]];
  *out = r;
  memset(&r, 0, sizeof r);
done:
  datamunge_stats_ReplicateDesign_free(&r);
  datamunge_free(member_start);
  datamunge_free(member_count);
  datamunge_free(members);
  datamunge_free(factor);
  datamunge_free(h);
  sv_prepared_free(&p);
  return status;
}

datamunge_status datamunge_stats_replicate_total(const datamunge_stats_ReplicateDesignView* design, const double* y,
                                                 size_t y_size, const bool* domain, size_t domain_size,
                                                 datamunge_stats_SurveyEstimate* out) {
  return sv_replicate_estimate(design, y, y_size, NULL, 0, domain, domain_size, out);
}

datamunge_status datamunge_stats_replicate_mean(const datamunge_stats_ReplicateDesignView* design, const double* y,
                                                size_t y_size, const bool* domain, size_t domain_size,
                                                datamunge_stats_SurveyEstimate* out) {
  double* ones = NULL;
  DATAMUNGE_TRY(sv_alloc(y_size, sizeof(double), (void**)&ones));
  for (size_t i = 0; i < y_size; ++i) ones[i] = 1.0;
  /* A non-NULL denominator even for empty y, so the estimate is a ratio. */
  static const double one = 1.0;
  const datamunge_status status =
      sv_replicate_estimate(design, y, y_size, ones ? ones : &one, y_size, domain, domain_size, out);
  datamunge_free(ones);
  return status;
}

datamunge_status datamunge_stats_replicate_ratio(const datamunge_stats_ReplicateDesignView* design,
                                                 const double* numerator, size_t numerator_size,
                                                 const double* denominator, size_t denominator_size, const bool* domain,
                                                 size_t domain_size, datamunge_stats_SurveyEstimate* out) {
  if (denominator_size != numerator_size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey: numerator and denominator must have one entry per unit");
  static const double one = 1.0;
  return sv_replicate_estimate(design, numerator, numerator_size, denominator ? denominator : &one, denominator_size,
                               domain, domain_size, out);
}

datamunge_status datamunge_stats_survey_total(const datamunge_stats_SurveyDesign* design, const double* y, size_t y_size,
                                              const bool* domain, size_t domain_size,
                                              datamunge_stats_SurveyEstimate* out) {
  sv_Prepared p;
  DATAMUNGE_TRY(sv_prepare(design, y_size, &p));
  double *d = NULL, *z = NULL;
  datamunge_status status = sv_alloc(p.n, sizeof(double), (void**)&d);
  if (status == DATAMUNGE_OK) status = sv_indicators(p.n, y, y_size, domain, domain_size, d);
  if (status == DATAMUNGE_OK) status = sv_alloc(p.n, sizeof(double), (void**)&z);
  if (status == DATAMUNGE_OK) {
    double total = 0, variance = 0;
    for (size_t i = 0; i < p.n; ++i) {
      z[i] = d[i] > 0 ? p.weights[i] * y[i] : 0.0;
      total += z[i];
    }
    status = sv_linearized_variance(&p, z, &variance);
    if (status == DATAMUNGE_OK) *out = sv_make_estimate(total, variance, p.z);
  }
  datamunge_free(d);
  datamunge_free(z);
  sv_prepared_free(&p);
  return status;
}

datamunge_status datamunge_stats_survey_ratio(const datamunge_stats_SurveyDesign* design, const double* numerator,
                                              size_t numerator_size, const double* denominator, size_t denominator_size,
                                              const bool* domain, size_t domain_size,
                                              datamunge_stats_SurveyEstimate* out) {
  sv_Prepared p;
  DATAMUNGE_TRY(sv_prepare(design, numerator_size, &p));
  double *d = NULL, *dx = NULL, *z = NULL;
  datamunge_status status = sv_alloc(p.n, sizeof(double), (void**)&d);
  if (status == DATAMUNGE_OK) status = sv_indicators(p.n, numerator, numerator_size, domain, domain_size, d);
  if (status == DATAMUNGE_OK) status = sv_alloc(p.n, sizeof(double), (void**)&dx);
  if (status == DATAMUNGE_OK) status = sv_indicators(p.n, denominator, denominator_size, domain, domain_size, dx);
  if (status == DATAMUNGE_OK) {
    double ty = 0, tx = 0;
    for (size_t i = 0; i < p.n; ++i)
      if (d[i] > 0) {
        ty += p.weights[i] * numerator[i];
        tx += p.weights[i] * denominator[i];
      }
    if (tx == 0) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey: the denominator total is zero");
    } else {
      const double r = ty / tx;
      status = sv_zeros(p.n, &z);
      if (status == DATAMUNGE_OK) {
        for (size_t i = 0; i < p.n; ++i)
          if (d[i] > 0) z[i] = p.weights[i] * (numerator[i] - r * denominator[i]) / tx;
        double variance = 0;
        status = sv_linearized_variance(&p, z, &variance);
        if (status == DATAMUNGE_OK) *out = sv_make_estimate(r, variance, p.z);
      }
    }
  }
  datamunge_free(d);
  datamunge_free(dx);
  datamunge_free(z);
  sv_prepared_free(&p);
  return status;
}

datamunge_status datamunge_stats_survey_mean(const datamunge_stats_SurveyDesign* design, const double* y, size_t y_size,
                                             const bool* domain, size_t domain_size,
                                             datamunge_stats_SurveyEstimate* out) {
  double* ones = NULL;
  DATAMUNGE_TRY(sv_alloc(y_size, sizeof(double), (void**)&ones));
  for (size_t i = 0; i < y_size; ++i) ones[i] = 1.0;
  const datamunge_status status = datamunge_stats_survey_ratio(design, y, y_size, ones, y_size, domain, domain_size, out);
  datamunge_free(ones);
  return status;
}

datamunge_status datamunge_stats_horvitz_thompson(const double* y, size_t n, const double* inclusion_probabilities,
                                                  size_t probability_count,
                                                  const datamunge_stats_HorvitzThompsonOptions* options,
                                                  datamunge_stats_HorvitzThompsonResult* out) {
  if (probability_count != n || n < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "horvitz_thompson: need at least two units with one probability each");
  if (!(options->confidence > 0 && options->confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "horvitz_thompson: confidence must lie in (0, 1)");
  if (options->has_population_size && !(isfinite(options->population_size) && options->population_size > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "horvitz_thompson: population size must be finite and positive");
  double total = 0, size = 0;
  for (size_t i = 0; i < n; ++i) {
    const double p = inclusion_probabilities[i];
    if (!isfinite(y[i]) || !(p > 0 && p <= 1))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "horvitz_thompson: values must be finite and probabilities in (0, 1]");
    total += y[i] / p;
    size += 1 / p;
  }
  double z = 0;
  DATAMUNGE_TRY(sv_quantile(options->confidence, &z));
  double* buffer = NULL;
  DATAMUNGE_TRY(sv_alloc(2 * n, sizeof(double), (void**)&buffer));
  double *weighted = buffer, *residual = buffer + n;
  const double mean = total / size;
  for (size_t i = 0; i < n; ++i) {
    weighted[i] = y[i] / inclusion_probabilities[i];
    residual[i] = (y[i] - mean) / (inclusion_probabilities[i] * size);
  }
  datamunge_stats_HorvitzThompsonResult r;
  memset(&r, 0, sizeof r);
  const double total_variance = sv_with_replacement_variance(weighted, n);
  r.total = sv_make_estimate(total, total_variance, z);
  r.hajek_mean = sv_make_estimate(mean, sv_with_replacement_variance(residual, n), z);
  datamunge_free(buffer);
  if (options->has_population_size) {
    const double N = options->population_size;
    r.has_ht_mean = true;
    r.ht_mean = sv_make_estimate(total / N, total_variance / (N * N), z);
  }
  r.estimated_population_size = size;
  r.sample_size = n;
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_horvitz_thompson_joint(const double* y, size_t n, datamunge_cmat_f64 joint_inclusion,
                                                        const datamunge_stats_JointInclusionOptions* options,
                                                        datamunge_stats_HorvitzThompsonResult* out) {
  if (n < 2 || joint_inclusion.rows != n || joint_inclusion.cols != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "horvitz_thompson_joint: need at least two units and an n by n joint-probability matrix");
  if (options->method != DATAMUNGE_STATS_SURVEY_VARIANCE_SEN_YATES_GRUNDY &&
      options->method != DATAMUNGE_STATS_SURVEY_VARIANCE_HORVITZ_THOMPSON)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "horvitz_thompson_joint: unknown variance method");
  double *pi = NULL, *residual = NULL;
  DATAMUNGE_TRY(sv_alloc(n, sizeof(double), (void**)&pi));
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < n; ++i) pi[i] = datamunge_cmat_f64_get(joint_inclusion, i, i);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      const double a = datamunge_cmat_f64_get(joint_inclusion, i, j);
      if (!isfinite(a) || a != datamunge_cmat_f64_get(joint_inclusion, j, i)) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                                 "horvitz_thompson_joint: joint probabilities must be finite and symmetric");
        goto done;
      }
      const double smaller = pi[j] < pi[i] ? pi[j] : pi[i]; /* std::min(pi[i], pi[j]) */
      if (!(a > 0 && a <= smaller * (1 + 1e-12))) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                                 "horvitz_thompson_joint: joint probabilities must lie in (0, min(pi_i, pi_j)]");
        goto done;
      }
    }
  {
    /* First-order checks, point estimates and the population-size option are shared. */
    const datamunge_stats_HorvitzThompsonOptions first = {options->has_population_size, options->population_size,
                                                          options->confidence};
    datamunge_stats_HorvitzThompsonResult r;
    if ((status = datamunge_stats_horvitz_thompson(y, n, pi, n, &first, &r)) != DATAMUNGE_OK) goto done;
    double z = 0, total_variance = 0, hajek_variance = 0;
    if ((status = sv_quantile(options->confidence, &z)) != DATAMUNGE_OK) goto done;
    if ((status = sv_joint_variance(y, n, joint_inclusion, options->method, &total_variance)) != DATAMUNGE_OK) goto done;
    r.negative_variance = r.negative_variance || total_variance < 0;
    r.total = sv_make_estimate(r.total.estimate, total_variance, z);
    if ((status = sv_alloc(n, sizeof(double), (void**)&residual)) != DATAMUNGE_OK) goto done;
    for (size_t i = 0; i < n; ++i) residual[i] = (y[i] - r.hajek_mean.estimate) / r.estimated_population_size;
    if ((status = sv_joint_variance(residual, n, joint_inclusion, options->method, &hajek_variance)) != DATAMUNGE_OK)
      goto done;
    r.negative_variance = r.negative_variance || hajek_variance < 0;
    r.hajek_mean = sv_make_estimate(r.hajek_mean.estimate, hajek_variance, z);
    if (r.has_ht_mean) {
      const double N = options->population_size;
      const double v = total_variance / (N * N);
      r.negative_variance = r.negative_variance || v < 0;
      r.ht_mean = sv_make_estimate(r.ht_mean.estimate, v, z);
    }
    *out = r;
  }
done:
  datamunge_free(pi);
  datamunge_free(residual);
  return status;
}

datamunge_status datamunge_stats_survey_score_covariance(const datamunge_stats_SurveyDesign* design,
                                                         datamunge_cmat_f64 scores, double** out) {
  *out = NULL;
  sv_Prepared p;
  DATAMUNGE_TRY(sv_prepare(design, scores.rows, &p));
  datamunge_status status = DATAMUNGE_OK;
  double *total = NULL, *mean = NULL, *v = NULL;
  const size_t q = scores.cols, clusters = p.psu_count, strata = p.strata;
  for (size_t i = 0; i < scores.rows; ++i)
    for (size_t a = 0; a < q; ++a)
      if (!isfinite(datamunge_cmat_f64_get(scores, i, a))) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey_score_covariance: scores must be finite");
        goto done;
      }
  if (q && (clusters > SIZE_MAX / q || q > SIZE_MAX / q)) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "survey: out of memory");
    goto done;
  }
  if ((status = sv_zeros(clusters * q, &total)) != DATAMUNGE_OK || (status = sv_zeros(strata * q, &mean)) != DATAMUNGE_OK ||
      (status = sv_zeros(q * q, &v)) != DATAMUNGE_OK)
    goto done;
  for (size_t i = 0; i < p.n; ++i)
    for (size_t a = 0; a < q; ++a) total[p.psu[i] * q + a] += datamunge_cmat_f64_get(scores, i, a);
  for (size_t c = 0; c < clusters; ++c)
    for (size_t a = 0; a < q; ++a)
      mean[p.psu_stratum[c] * q + a] += total[c * q + a] / (double)p.stratum_psus[p.psu_stratum[c]];
  for (size_t s = 0; s < strata; ++s)
    if (p.stratum_psus[s] == 1 && p.stratum_fraction[s] != 1 && p.lonely != DATAMUNGE_STATS_LONELY_PSU_CERTAINTY) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey: stratum with a single PSU (set lonely_psu)");
      goto done;
    }
  for (size_t c = 0; c < clusters; ++c) {
    const size_t s = p.psu_stratum[c];
    const double nh = (double)p.stratum_psus[s];
    if (p.stratum_psus[s] == 1) continue;
    const double factor = (1 - p.stratum_fraction[s]) * nh / (nh - 1);
    for (size_t a = 0; a < q; ++a)
      for (size_t b = 0; b < q; ++b)
        v[a * q + b] += factor * (total[c * q + a] - mean[s * q + a]) * (total[c * q + b] - mean[s * q + b]);
  }
  *out = v;
  v = NULL;
done:
  datamunge_free(total);
  datamunge_free(mean);
  datamunge_free(v);
  sv_prepared_free(&p);
  return status;
}

datamunge_status datamunge_stats_survey_degrees_of_freedom(const datamunge_stats_SurveyDesign* design,
                                                           const bool* domain, size_t domain_size, double* out) {
  sv_Prepared p;
  DATAMUNGE_TRY(sv_prepare(design, design->weight_count, &p));
  datamunge_status status = DATAMUNGE_OK;
  unsigned char *psu = NULL, *stratum = NULL;
  if (domain_size != 0 && domain_size != p.n) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey_degrees_of_freedom: domain must have one entry per unit");
    goto done;
  }
  if ((status = sv_alloc(p.psu_count, 1, (void**)&psu)) != DATAMUNGE_OK ||
      (status = sv_alloc(p.strata, 1, (void**)&stratum)) != DATAMUNGE_OK)
    goto done;
  memset(psu, 0, p.psu_count);
  memset(stratum, 0, p.strata);
  for (size_t i = 0; i < p.n; ++i)
    if (domain_size == 0 || domain[i]) {
      psu[p.psu[i]] = 1;
      stratum[p.psu_stratum[p.psu[i]]] = 1;
    }
  {
    size_t psus = 0, strata = 0;
    for (size_t c = 0; c < p.psu_count; ++c) psus += psu[c];
    for (size_t s = 0; s < p.strata; ++s) strata += stratum[s];
    *out = (double)psus - (double)strata;
  }
done:
  datamunge_free(psu);
  datamunge_free(stratum);
  sv_prepared_free(&p);
  return status;
}
