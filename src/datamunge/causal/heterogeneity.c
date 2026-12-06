/** @file heterogeneity.c
 *  @brief Subgroup averages and the HC1 linear projection of conditional effects. */
#include <datamunge/causal/heterogeneity.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

datamunge_status datamunge_causal_aipw_pseudo_outcomes(double ate, datamunge_cvec_f64 influence,
                                                       datamunge_vec_f64 out) {
  if (out.size != influence.size || (out.size && (!out.data || !influence.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "aipw_pseudo_outcomes: output size differs from influence");
  for (size_t i = 0; i < out.size; ++i)
    *datamunge_vec_f64_at(out, i) = ate + datamunge_cvec_f64_get(influence, i);
  return DATAMUNGE_OK;
}

/** @brief A borrowed subgroup label paired with its original row index. */
typedef struct GroupRow {
  datamunge_text label; /**< Label bytes. */
  size_t row;          /**< Original input order, used to break label ties. */
} GroupRow;

/** @brief An accumulated subgroup, with its earliest index and raw sums. */
typedef struct GroupSum {
  size_t first; /**< First unit in input order. */
  size_t size;  /**< Unit count. */
  double sum;   /**< Pseudo-outcome sum. */
  double sq;    /**< Sum of squared pseudo-outcomes. */
} GroupSum;

/** @brief Reports an allocation error in a conditional effect calculation. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "causal heterogeneity: out of memory");
}

/** @brief Compares two byte strings, including labels with embedded zeros. */
static int compare_label(datamunge_text a, datamunge_text b) {
  const size_t common = a.size < b.size ? a.size : b.size;
  const int order = common ? memcmp(a.data, b.data, common) : 0;
  return order ? order : (a.size > b.size) - (a.size < b.size);
}

/** @brief Sorts by label then input row, retaining the sum order of each group. */
static int compare_row(const void* lhs, const void* rhs) {
  const GroupRow* a = lhs;
  const GroupRow* b = rhs;
  const int order = compare_label(a->label, b->label);
  return order ? order : (a->row > b->row) - (a->row < b->row);
}

/** @brief Orders accumulated groups by first appearance. */
static int compare_first(const void* lhs, const void* rhs) {
  const size_t a = ((const GroupSum*)lhs)->first, b = ((const GroupSum*)rhs)->first;
  return (a > b) - (a < b);
}

void datamunge_causal_SubgroupEffect_array_free(datamunge_causal_SubgroupEffect* groups, size_t n_groups) {
  if (!groups) return;
  for (size_t i = 0; i < n_groups; ++i) datamunge_free((void*)groups[i].group.data);
  datamunge_free(groups);
}

/** @brief Summarizes the label runs in original unit order. */
static size_t group_sums(const GroupRow* rows, datamunge_cvec_f64 outcomes, GroupSum* sums) {
  size_t count = 0;
  for (size_t i = 0; i < outcomes.size; ++i) {
    if (!i || compare_label(rows[i - 1].label, rows[i].label) != 0) {
      if (sums) sums[count].first = rows[i].row;
      ++count;
    }
    if (sums) {
      const double y = datamunge_cvec_f64_get(outcomes, rows[i].row);
      GroupSum* sum = &sums[count - 1];
      ++sum->size;
      sum->sum += y;
      sum->sq += y * y;
    }
  }
  return count;
}

/** @brief Copies labels and produces the normal intervals for groups in first-appearance order. */
static datamunge_status group_results(const GroupSum* sums, const datamunge_text* labels, size_t n, double z,
                                       datamunge_causal_SubgroupEffect* out) {
  for (size_t i = 0; i < n; ++i) {
    const GroupSum* group = &sums[i];
    if (group->size < 2)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "subgroup_effects: each subgroup needs at least two units");
    const double count = (double)group->size;
    const double mean = group->sum / count;
    const double variance = (group->sq - count * mean * mean) / (count - 1);
    const double se = sqrt((variance > 0.0 ? variance : 0.0) / count);
    const datamunge_text source = labels[group->first];
    char* copy = NULL;
    DATAMUNGE_TRY(datamunge_text_dup(source, &copy));
    out[i] = (datamunge_causal_SubgroupEffect){{copy, source.size}, group->size, mean, se, mean - z * se, mean + z * se};
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_subgroup_effects(datamunge_cvec_f64 pseudo_outcome,
    const datamunge_text* group, size_t n_group, double confidence,
    datamunge_causal_SubgroupEffect** out, size_t* n_out) {
  if (pseudo_outcome.size != n_group || (n_group && (!group || !pseudo_outcome.data)) || !out || !n_out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "subgroup_effects: one group per unit");
  if (!(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "subgroup_effects: confidence must lie in (0, 1)");

  double z;
  DATAMUNGE_TRY(datamunge_random_normal_quantile(0.5 + confidence / 2, 0.0, 1.0, &z));
  if (!n_group) {
    *out = NULL;
    *n_out = 0;
    return DATAMUNGE_OK;
  }

  GroupRow* rows = datamunge_calloc(n_group, sizeof(*rows));
  if (!rows) return no_memory();
  for (size_t i = 0; i < n_group; ++i) {
    if (group[i].size && !group[i].data) {
      datamunge_free(rows);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "subgroup_effects: invalid group label");
    }
    rows[i] = (GroupRow){group[i], i};
  }
  qsort(rows, n_group, sizeof(*rows), compare_row);
  const size_t n = group_sums(rows, pseudo_outcome, NULL);
  GroupSum* sums = datamunge_calloc(n, sizeof(*sums));
  datamunge_causal_SubgroupEffect* result = datamunge_calloc(n, sizeof(*result));
  datamunge_status status;
  if (sums && result) {
    group_sums(rows, pseudo_outcome, sums);
    qsort(sums, n, sizeof(*sums), compare_first);
    status = group_results(sums, group, n, z, result);
  } else {
    status = no_memory();
  }
  datamunge_free(rows);
  datamunge_free(sums);
  if (status != DATAMUNGE_OK) {
    datamunge_causal_SubgroupEffect_array_free(result, n);
    return status;
  }
  *out = result;
  *n_out = n;
  return DATAMUNGE_OK;
}

/** @brief Reads one design entry, inserting the intercept as column zero. */
static double design_entry(datamunge_cmat_f64 x, size_t i, size_t j) {
  return j ? datamunge_cmat_f64_get(x, i, j - 1) : 1.0;
}

/** @brief Forms the Gram matrix and inverts it by pivoted Gauss–Jordan elimination. */
static datamunge_status invert_gram(datamunge_cmat_f64 x, size_t p, double* a) {
  const size_t stride = 2 * p;
  for (size_t i = 0; i < x.rows; ++i)
    for (size_t r = 0; r < p; ++r)
      for (size_t c = 0; c < p; ++c) a[r * stride + c] += design_entry(x, i, r) * design_entry(x, i, c);
  for (size_t r = 0; r < p; ++r) a[r * stride + p + r] = 1.0;
  for (size_t c = 0; c < p; ++c) {
    size_t pivot = c;
    for (size_t r = c + 1; r < p; ++r)
      if (fabs(a[r * stride + c]) > fabs(a[pivot * stride + c])) pivot = r;
    if (pivot != c)
      for (size_t j = 0; j < stride; ++j) {
        const double value = a[c * stride + j];
        a[c * stride + j] = a[pivot * stride + j];
        a[pivot * stride + j] = value;
      }
    double* row = a + c * stride;
    const double diagonal = row[c];
    if (fabs(diagonal) < 1e-10 * (double)x.rows)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "best_linear_projection: collinear covariates");
    for (size_t j = 0; j < stride; ++j) row[j] /= diagonal;
    for (size_t r = 0; r < p; ++r) {
      if (r == c) continue;
      double* target = a + r * stride;
      const double f = target[c];
      for (size_t j = 0; j < stride; ++j) target[j] -= f * row[j];
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Applies the Gram inverse and accumulates the HC1 sandwich covariance. */
static void projection(datamunge_cmat_f64 x, datamunge_cvec_f64 y, const double* inverse,
                       double* xty, double* meat, double* variance, datamunge_causal_LinearCate* out) {
  const size_t n = x.rows, p = out->n_coefficients, stride = 2 * p;
  for (size_t i = 0; i < n; ++i)
    for (size_t r = 0; r < p; ++r) xty[r] += design_entry(x, i, r) * datamunge_cvec_f64_get(y, i);
  for (size_t r = 0; r < p; ++r)
    for (size_t c = 0; c < p; ++c) out->coefficients[r] += inverse[r * stride + c] * xty[c];
  for (size_t i = 0; i < n; ++i) {
    double fit = 0;
    for (size_t r = 0; r < p; ++r) fit += design_entry(x, i, r) * out->coefficients[r];
    out->cate[i] = fit;
    const double error = datamunge_cvec_f64_get(y, i) - fit;
    const double e2 = error * error;
    for (size_t r = 0; r < p; ++r)
      for (size_t c = 0; c < p; ++c) meat[r * p + c] += e2 * design_entry(x, i, r) * design_entry(x, i, c);
  }
  const double scale = (double)n / (double)(n - p);
  for (size_t r = 0; r < p; ++r)
    for (size_t c = 0; c < p; ++c) {
      double sum = 0;
      for (size_t k = 0; k < p; ++k)
        for (size_t l = 0; l < p; ++l)
          sum += inverse[r * stride + k] * meat[k * p + l] * inverse[l * stride + c];
      variance[r * p + c] = scale * sum;
    }
}

/** @brief Calculates coefficient standard errors and per-unit pointwise limits. */
static datamunge_status projection_intervals(datamunge_cmat_f64 x, const double* variance, double confidence,
                                               datamunge_causal_LinearCate* out) {
  const size_t p = out->n_coefficients;
  for (size_t r = 0; r < p; ++r) out->standard_errors[r] = sqrt(variance[r * p + r]);
  double z;
  DATAMUNGE_TRY(datamunge_random_normal_quantile(0.5 + confidence / 2, 0.0, 1.0, &z));
  for (size_t i = 0; i < x.rows; ++i) {
    double v = 0;
    for (size_t r = 0; r < p; ++r)
      for (size_t c = 0; c < p; ++c) v += design_entry(x, i, r) * variance[r * p + c] * design_entry(x, i, c);
    const double se = sqrt(v > 0.0 ? v : 0.0);
    out->cate_lower[i] = out->cate[i] - z * se;
    out->cate_upper[i] = out->cate[i] + z * se;
  }
  return DATAMUNGE_OK;
}

void datamunge_causal_LinearCate_free(datamunge_causal_LinearCate* result) {
  if (!result) return;
  datamunge_free(result->coefficients);
  datamunge_free(result->cate);
  *result = (datamunge_causal_LinearCate){0};
}

datamunge_status datamunge_causal_best_linear_projection(datamunge_cvec_f64 pseudo_outcome,
    datamunge_cmat_f64 x, double confidence, datamunge_causal_LinearCate* out) {
  const size_t n = pseudo_outcome.size;
  if (x.rows != n || (n && x.cols && !x.data) || (n && !pseudo_outcome.data) || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "best_linear_projection: one covariate row per unit");
  if (n < 2 || x.cols >= n - 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "best_linear_projection: need more units than coefficients");
  if (!(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "best_linear_projection: confidence must lie in (0, 1)");
  const size_t p = x.cols + 1;
  if (p > (SIZE_MAX / (4 * sizeof(double))) / p) return no_memory();
  const size_t cells = p * p;

  double* tmp = datamunge_calloc(4 * cells, sizeof(double));
  double* xty = datamunge_calloc(p, sizeof(double));
  datamunge_causal_LinearCate fit = {.n_coefficients = p, .n_cases = n};
  fit.coefficients = datamunge_calloc(p, 2 * sizeof(double));
  fit.cate = datamunge_calloc(n, 3 * sizeof(double));
  datamunge_status status = (tmp && xty && fit.coefficients && fit.cate) ? invert_gram(x, p, tmp) : no_memory();
  if (status == DATAMUNGE_OK) {
    fit.standard_errors = fit.coefficients + p;
    fit.cate_lower = fit.cate + n;
    fit.cate_upper = fit.cate + n + n;
    projection(x, pseudo_outcome, tmp + p, xty, tmp + 2 * cells, tmp + 3 * cells, &fit);
    status = projection_intervals(x, tmp + 3 * cells, confidence, &fit);
  }
  datamunge_free(xty);
  datamunge_free(tmp);
  if (status != DATAMUNGE_OK) {
    datamunge_causal_LinearCate_free(&fit);
    return status;
  }
  *out = fit;
  return DATAMUNGE_OK;
}
