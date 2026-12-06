/** @file matching.c
 *  @brief Logistic propensity scores, nearest-neighbor matching and treatment contrasts.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/causal/matching.h>
#include <datamunge/stats/glm.h>

#include "balance_impl.h"

#include <math.h>
#include <stdlib.h>

/** @brief Counts treatment arms while validating treatment labels.
 *  @param treatment Indicators to validate.
 *  @param count Receives counts in control, treated order, initially zero.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
static datamunge_status arm_counts(datamunge_cvec_i32 treatment, size_t count[2]) {
  if (treatment.size && !treatment.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "matching: missing treatment data");
  for (size_t i = 0; i < treatment.size; ++i) {
    const int a = datamunge_cvec_i32_get(treatment, i);
    if (a != 0 && a != 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "matching: treatment must be 0 or 1");
    ++count[a];
  }
  if (!count[0] || !count[1])
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "matching: both treatment groups need units");
  return DATAMUNGE_OK;
}

/** @brief Validates a matching covariate matrix, allowing the empty design.
 *  @param covariates Optional finite design columns.
 *  @param n Number of units.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
static datamunge_status check_covariates(datamunge_cmat_f64 covariates, size_t n) {
  if (covariates.cols && covariates.rows != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "matching: covariates need one row per unit");
  return datamunge_causal_finite_covariates(covariates);
}

datamunge_causal_PropensityMatchOptions datamunge_causal_PropensityMatchOptions_default(void) {
  return (datamunge_causal_PropensityMatchOptions){.ratio=1, .order=DATAMUNGE_CAUSAL_MATCH_LARGEST};
}

void datamunge_causal_PropensityMatch_clear(datamunge_causal_PropensityMatch* match) {
  if (!match) return;
  datamunge_free(match->propensity);
  datamunge_free(match->weights);
  datamunge_free(match->subclass);
  datamunge_free(match->offsets);
  datamunge_free(match->controls);
  datamunge_causal_CovariateBalance_clear(&match->before);
  datamunge_causal_CovariateBalance_clear(&match->after);
  *match = (datamunge_causal_PropensityMatch){0};
}

datamunge_status datamunge_causal_propensity_scores(datamunge_cvec_i32 treatment, datamunge_cmat_f64 covariates,
                                                   datamunge_vec_f64 out) {
  const size_t n = treatment.size;
  size_t count[2] = {0};
  DATAMUNGE_TRY(arm_counts(treatment, count));
  DATAMUNGE_TRY(check_covariates(covariates, n));
  if (out.size != n || !out.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "propensity_scores: output needs one entry per unit");
  if (covariates.cols >= PTRDIFF_MAX || n > SIZE_MAX / (covariates.cols + 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "propensity_scores: design too large");
  const size_t p = covariates.cols + 1;
  if (n <= p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: insufficient observations for the number of coefficients");
  double* design = datamunge_calloc(n * p, sizeof(double));
  double* y = datamunge_calloc(n, sizeof(double));
  datamunge_status status;
  if (!design || !y) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "propensity_scores: allocation failed");
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    y[i] = datamunge_cvec_i32_get(treatment, i);
    design[i * p] = 1;
    for (size_t j = 1; j < p; ++j) design[i * p + j] = datamunge_cmat_f64_get(covariates, i, j - 1);
  }
  datamunge_stats_GLMOptions options = datamunge_stats_GLMOptions_default();
  options.family = DATAMUNGE_STATS_GLM_BINOMIAL;
  datamunge_stats_GLMResult fit = {0};
  status = datamunge_stats_glm_fit(datamunge_cmat_f64_of(design, n, p), datamunge_cvec_f64_of(y, n),
      (datamunge_cvec_f64){0}, (datamunge_cvec_f64){0}, &options, &fit);
  if (status == DATAMUNGE_OK) {
    if (!fit.converged || fit.boundary)
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "propensity_scores: logistic fit did not converge or separates the groups");
    else
      for (size_t i = 0; i < n; ++i) *datamunge_vec_f64_at(out, i) = fit.fitted[i];
  }
  datamunge_stats_GLMResult_clear(&fit);
done:
  datamunge_free(y);
  datamunge_free(design);
  return status;
}

/** @brief Candidate treated row and its signed sort key. */
typedef struct MatchOrderRow {
  size_t index; /**< Original row index, also the tie-break key. */
  double key;   /**< Distance scale, negated for descending order. */
} MatchOrderRow;

/** @brief One control attached to a treated row.
 *  Links are indices into a reallocatable buffer. */
typedef struct MatchLink {
  size_t control; /**< Original control row. */
  size_t next;    /**< Next link index, or SIZE_MAX at the end. */
} MatchLink;

/** @brief Match chain of one treated row. */
typedef struct MatchChain {
  size_t first; /**< First link index, used when size is nonzero. */
  size_t last;  /**< Last link index, used when size is nonzero. */
  size_t size;  /**< Number of links appended. */
} MatchChain;

/** @brief Storage used by the greedy search. */
typedef struct MatchSearch {
  const double* distance;       /**< Score on the chosen distance scale. */
  double caliper;               /**< Maximum permitted distance. */
  int replace;                  /**< Whether controls may be reused across treated rows. */
  const size_t* controls;       /**< Control rows in input order. */
  size_t control_count;         /**< Number of control rows. */
  size_t* owner;                /**< Last treated row linked to each control, or SIZE_MAX. */
  MatchChain* chains;            /**< Link chain for each original row. */
  MatchLink* links;              /**< Storage for all appended links. */
  size_t size;                  /**< Number of links. */
  size_t capacity;              /**< Link buffer capacity. */
} MatchSearch;

/** @brief Orders treated rows by key, keeping original row order for ties.
 *  @param left First treated row record.
 *  @param right Second treated row record.
 *  @return Negative, zero or positive according to the sorted order. */
static int match_order(const void* left, const void* right) {
  const MatchOrderRow* a = left;
  const MatchOrderRow* b = right;
  if (a->key < b->key) return -1;
  if (a->key > b->key) return 1;
  return (a->index > b->index) - (a->index < b->index);
}

/** @brief Finds the nearest admissible control, honoring the original directional tie rule.
 *  @param search Current search state.
 *  @param t Treated row to match.
 *  @return Control row index, or SIZE_MAX if no row is admissible. */
static size_t nearest(const MatchSearch* search, size_t t) {
  size_t best = SIZE_MAX;
  double best_distance = INFINITY;
  for (size_t i = 0; i < search->control_count; ++i) {
    const size_t c = search->controls[i], owner = search->owner[c];
    if (search->replace ? owner == t : owner != SIZE_MAX) continue;
    const double dist = fabs(search->distance[t] - search->distance[c]);
    const int later_wins = search->distance[c] < search->distance[t];
    if (dist <= search->caliper && (dist < best_distance || (dist == best_distance && later_wins))) {
      best_distance = dist;
      best = c;
    }
  }
  return best;
}

/** @brief Appends a selected control to the treated row's chain.
 *  @param search Mutable search storage.
 *  @param t Treated row.
 *  @param c Control row.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or DATAMUNGE_LENGTH_ERROR. */
static datamunge_status link_match(MatchSearch* search, size_t t, size_t c) {
  if (search->size == search->capacity) {
    if (search->capacity > SIZE_MAX / (2 * sizeof(MatchLink)))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "match_on_propensity: too many matches");
    const size_t capacity = search->capacity ? 2 * search->capacity : 16;
    MatchLink* resized = datamunge_realloc(search->links, capacity * sizeof(MatchLink));
    if (!resized) return datamunge_error(DATAMUNGE_NO_MEMORY, "matching: allocation failed");
    search->links = resized;
    search->capacity = capacity;
  }
  const size_t pos = search->size++;
  MatchChain* chain = &search->chains[t];
  search->links[pos] = (MatchLink){c, SIZE_MAX};
  if (chain->size)
    search->links[chain->last].next = pos;
  else
    chain->first = pos;
  chain->last = pos;
  ++chain->size;
  search->owner[c] = t;
  return DATAMUNGE_OK;
}

/** @brief Performs one-row-at-a-time matching with replacement or roundwise matching without it.
 *  @param search Mutable search state.
 *  @param treated Treated rows in desired order.
 *  @param count Number of treated rows.
 *  @param ratio Maximum number of matches per treated row.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or DATAMUNGE_LENGTH_ERROR. */
static datamunge_status run_search(MatchSearch* search, const MatchOrderRow* treated, size_t count, size_t ratio) {
  if (search->replace) {
    for (size_t i = 0; i < count; ++i) {
      const size_t t = treated[i].index;
      for (size_t k = 0; k < ratio; ++k) {
        const size_t c = nearest(search, t);
        if (c == SIZE_MAX) break;
        DATAMUNGE_TRY(link_match(search, t, c));
      }
    }
  } else {
    for (size_t round = 0; round < ratio; ++round) {
      const size_t before = search->size;
      for (size_t i = 0; i < count; ++i) {
        const size_t t = treated[i].index;
        if (search->chains[t].size < round) continue;
        const size_t c = nearest(search, t);
        if (c != SIZE_MAX) DATAMUNGE_TRY(link_match(search, t, c));
      }
      if (search->size == before) break;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Populates arm counts, normalized weights and flattened matched control lists.
 *  @param search Completed search.
 *  @param treated Treated rows in matching order.
 *  @param treated_count Number of treated rows.
 *  @param result Receives weighted match lists and diagnostics counts.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
static datamunge_status assemble_matches(const MatchSearch* search, const MatchOrderRow* treated,
                                         size_t treated_count, datamunge_causal_PropensityMatch* result) {
  for (size_t i = 0; i < result->size; ++i) result->subclass[i] = SIZE_MAX;
  for (size_t i = 0; i < treated_count; ++i) {
    const size_t t = treated[i].index;
    const MatchChain chain = search->chains[t];
    if (!chain.size) continue;
    result->weights[t] = 1.0;
    ++result->matched_treated;
    if (!search->replace) result->subclass[t] = t;
    for (size_t k = chain.first; k != SIZE_MAX; k = search->links[k].next) {
      const size_t c = search->links[k].control;
      result->weights[c] += 1.0 / (double)chain.size;
      if (!search->replace) result->subclass[c] = t;
    }
  }
  double control_total = 0;
  for (size_t i = 0; i < search->control_count; ++i) {
    const size_t c = search->controls[i];
    if (result->weights[c] > 0) {
      ++result->matched_controls;
      control_total += result->weights[c];
    }
  }
  const double renormalize = (double)result->matched_controls / control_total;
  for (size_t i = 0; i < search->control_count; ++i) result->weights[search->controls[i]] *= renormalize;

  result->controls = datamunge_calloc(search->size, sizeof(size_t));
  if (!result->controls) return datamunge_error(DATAMUNGE_NO_MEMORY, "matching: allocation failed");
  size_t pos = 0;
  for (size_t i = 0; i < result->size; ++i) {
    const MatchChain chain = search->chains[i];
    if (chain.size)
      for (size_t k = chain.first; k != SIZE_MAX; k = search->links[k].next) result->controls[pos++] = search->links[k].control;
    result->offsets[i + 1] = pos;
  }
  return DATAMUNGE_OK;
}

/** @brief Evaluates a whole-sample standard-deviation caliper.
 *  @param distance Scores on the selected distance scale.
 *  @param n Number of scores, at least two.
 *  @param multiplier Caliper width in standard deviations.
 *  @return Caliper on the distance scale. */
static double caliper_width(const double* distance, size_t n, double multiplier) {
  double mean = 0, ss = 0;
  for (size_t i = 0; i < n; ++i) mean += distance[i];
  mean /= (double)n;
  for (size_t i = 0; i < n; ++i) {
    const double d = distance[i] - mean;
    ss += d * d;
  }
  return multiplier * sqrt(ss / (double)(n - 1));
}

datamunge_status datamunge_causal_match_on_propensity(datamunge_cvec_i32 treatment, datamunge_cvec_f64 propensity,
    datamunge_cmat_f64 covariates, const datamunge_causal_PropensityMatchOptions* options,
    datamunge_causal_PropensityMatch* out) {
  const size_t n = treatment.size;
  size_t count[2] = {0};
  DATAMUNGE_TRY(arm_counts(treatment, count));
  if (propensity.size != n || !propensity.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "match_on_propensity: propensity needs one entry per unit");
  DATAMUNGE_TRY(check_covariates(covariates, n));
  const datamunge_causal_PropensityMatchOptions opt = options ? *options :
      datamunge_causal_PropensityMatchOptions_default();
  if (!opt.ratio)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "match_on_propensity: ratio must be positive");
  if (opt.has_caliper && !(opt.caliper > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "match_on_propensity: caliper must be positive");
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "match_on_propensity: missing output");
  if (n == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "match_on_propensity: too many units");

  datamunge_causal_PropensityMatch result = {.size=n};
  double* distance = datamunge_calloc(n, sizeof(double));
  size_t* controls = datamunge_calloc(count[0], sizeof(size_t));
  MatchOrderRow* treated = datamunge_calloc(count[1], sizeof(MatchOrderRow));
  MatchSearch search = {.distance=distance, .replace=opt.replace, .controls=controls, .control_count=count[0]};
  search.owner = datamunge_calloc(n, sizeof(size_t));
  search.chains = datamunge_calloc(n, sizeof(MatchChain));
  result.propensity = datamunge_calloc(n, sizeof(double));
  result.weights = datamunge_calloc(n, sizeof(double));
  result.subclass = datamunge_calloc(n, sizeof(size_t));
  result.offsets = datamunge_calloc(n + 1, sizeof(size_t));
  datamunge_status status;
  if (!distance || !controls || !treated || !search.owner || !search.chains ||
      !result.propensity || !result.weights || !result.subclass || !result.offsets) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "matching: allocation failed");
    goto done;
  }

  size_t t = 0, c = 0;
  for (size_t i = 0; i < n; ++i) {
    const double p = datamunge_cvec_f64_get(propensity, i);
    if (!(p > 0 && p < 1)) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "match_on_propensity: propensities must lie strictly in (0, 1)");
      goto done;
    }
    result.propensity[i] = p;
    distance[i] = opt.logit_distance ? log(p / (1 - p)) : p;
    search.owner[i] = SIZE_MAX;
    if (datamunge_cvec_i32_get(treatment, i))
      treated[t++] = (MatchOrderRow){i, opt.order == DATAMUNGE_CAUSAL_MATCH_LARGEST ? -distance[i] : distance[i]};
    else
      controls[c++] = i;
  }
  result.caliper_width = opt.has_caliper ? caliper_width(distance, n, opt.caliper) : INFINITY;
  search.caliper = result.caliper_width;
  if (opt.order == DATAMUNGE_CAUSAL_MATCH_LARGEST || opt.order == DATAMUNGE_CAUSAL_MATCH_SMALLEST)
    qsort(treated, count[1], sizeof *treated, match_order);
  status = run_search(&search, treated, count[1], opt.ratio);
  if (status != DATAMUNGE_OK) goto done;
  if (!search.size) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "match_on_propensity: no treated unit has a match within the caliper");
    goto done;
  }
  status = assemble_matches(&search, treated, count[1], &result);
  if (status != DATAMUNGE_OK) goto done;
  status = datamunge_causal_covariate_balance(treatment, covariates,
      (datamunge_cvec_f64){0}, (datamunge_cvec_f64){0}, &result.before);
  if (status == DATAMUNGE_OK)
    status = datamunge_causal_covariate_balance(treatment, covariates,
        datamunge_cvec_f64_of(result.weights, n), (datamunge_cvec_f64){0}, &result.after);
done:
  datamunge_free(search.links);
  datamunge_free(search.chains);
  datamunge_free(search.owner);
  datamunge_free(treated);
  datamunge_free(controls);
  datamunge_free(distance);
  if (status == DATAMUNGE_OK) *out = result;
  else datamunge_causal_PropensityMatch_clear(&result);
  return status;
}

datamunge_status datamunge_causal_propensity_score_match(datamunge_cvec_i32 treatment, datamunge_cmat_f64 covariates,
    const datamunge_causal_PropensityMatchOptions* options, datamunge_causal_PropensityMatch* out) {
  const size_t n = treatment.size;
  double* propensity = datamunge_calloc(n, sizeof(double));
  if (n && !propensity) return datamunge_error(DATAMUNGE_NO_MEMORY, "propensity_scores: allocation failed");
  datamunge_status status = datamunge_causal_propensity_scores(treatment, covariates, datamunge_vec_f64_of(propensity, n));
  if (status == DATAMUNGE_OK)
    status = datamunge_causal_match_on_propensity(treatment, datamunge_cvec_f64_of(propensity, n), covariates, options, out);
  datamunge_free(propensity);
  return status;
}

datamunge_status datamunge_causal_matched_effect(datamunge_cvec_f64 outcome, datamunge_cvec_i32 treatment,
    datamunge_cvec_f64 weights, datamunge_cvec_sz subclass, double confidence,
    datamunge_causal_MatchedEffect* out) {
  if (subclass.size != treatment.size || (subclass.size && !subclass.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "matched_effect: outcome, treatment and match must describe the same units");
  datamunge_cvec_sz groups = {0};
  for (size_t i = 0; i < subclass.size; ++i)
    if (datamunge_cvec_sz_get(subclass, i) != SIZE_MAX) {
      groups = subclass;
      break;
    }
  return datamunge_causal_weighted_contrast(outcome, treatment, weights, groups, 1, confidence, out);
}
