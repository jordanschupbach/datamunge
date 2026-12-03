/** @file cluster_covariance.c
 *  @brief Inclusion-exclusion for clustered coefficient-space scores.
 */
#include <datamunge/stats/cluster_covariance.h>

#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <string.h>

/** @brief Midpoint without overflow, correctly rounded where possible (algorithm of P0811R3). */
static long double cc_midpoint(long double a, long double b) {
  const long double lo = LDBL_MIN * 2, hi = LDBL_MAX / 2;
  const long double abs_a = a < 0 ? -a : a;
  const long double abs_b = b < 0 ? -b : b;
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief Adds multiplier * midpoint(a_i b_j, b_i a_j) to the lower triangle of @p sum (rank x rank). */
static void cc_add_cross_product(long double* sum, size_t rank, const long double* a, const long double* b,
                                 long double multiplier) {
  size_t i, j;
  for (i = 0; i < rank; ++i)
    for (j = 0; j <= i; ++j) sum[i * rank + j] += multiplier * cc_midpoint(a[i] * b[j], b[i] * a[j]);
}

/** @brief Population count of @p x. */
static unsigned cc_popcount(size_t x) {
  unsigned c = 0;
  for (; x; x &= x - 1) ++c;
  return c;
}

/** @brief Lexicographic comparison of the keys of rows @p a and @p b. */
static int cc_key_less(const int64_t* const* labels, const size_t* dims, size_t nd, size_t a, size_t b) {
  size_t j;
  for (j = 0; j < nd; ++j) {
    const int64_t x = labels[dims[j]][a], y = labels[dims[j]][b];
    if (x != y) return x < y;
  }
  return 0;
}

/** @brief Whether rows @p a and @p b have equal keys. */
static int cc_key_equal(const int64_t* const* labels, const size_t* dims, size_t nd, size_t a, size_t b) {
  size_t j;
  for (j = 0; j < nd; ++j)
    if (labels[dims[j]][a] != labels[dims[j]][b]) return 0;
  return 1;
}

/** @brief Stable bottom-up merge sort of row indices by key (@p tmp has n slots). */
static void cc_sort_rows(size_t* idx, size_t* tmp, size_t n, const int64_t* const* labels, const size_t* dims,
                         size_t nd) {
  size_t width;
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n;
      const size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = cc_key_less(labels, dims, nd, idx[j], idx[i]) ? idx[j++] : idx[i++];
      while (i < mid) tmp[k++] = idx[i++];
      while (j < hi) tmp[k++] = idx[j++];
    }
    memcpy(idx, tmp, n * sizeof(size_t));
  }
}

void datamunge_stats_ClusterCovarianceResult_free(datamunge_stats_ClusterCovarianceResult* r) {
  size_t c, g;
  if (!r) return;
  for (c = 0; c < r->ncomponents; ++c) {
    datamunge_stats_ClusterCovarianceComponent* comp = &r->components[c];
    for (g = 0; g < comp->ngroups; ++g) datamunge_free(comp->groups[g].labels);
    datamunge_free(comp->groups);
    datamunge_free(comp->dimensions);
  }
  datamunge_free(r->components);
  datamunge_free(r->covariance);
  memset(r, 0, sizeof *r);
}

/** @brief Allocation-failure status. */
static datamunge_status cc_no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "LM cluster covariance: out of memory");
}

datamunge_status datamunge_stats_cluster_covariance_from_scores(const long double* scores, size_t n, size_t rank,
                                                                const int64_t* const* labels, size_t ndims,
                                                                size_t residual_df, int finite_sample_adjustment,
                                                                datamunge_stats_ClusterCovarianceResult* out) {
  datamunge_stats_ClusterCovarianceResult result;
  long double* sum = NULL;
  long double* totals = NULL;
  size_t* idx = NULL;
  size_t* tmp = NULL;
  size_t subsets, mask, i, j;
  datamunge_status st = DATAMUNGE_OK;
  memset(&result, 0, sizeof result);
  if (ndims == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LM cluster covariance: specify at least one clustering dimension");
  if (ndims >= sizeof(size_t) * 8)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LM cluster covariance: too many subsets for the index range");
  if (rank && rank > (size_t)-1 / rank / sizeof(long double)) return cc_no_memory();
  subsets = (size_t)1 << ndims;
  result.rank = rank;
  sum = (long double*)datamunge_alloc((rank ? rank * rank : 1) * sizeof(long double));
  idx = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  tmp = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  result.components = (datamunge_stats_ClusterCovarianceComponent*)datamunge_alloc(
      (subsets - 1) * sizeof(datamunge_stats_ClusterCovarianceComponent));
  if (!sum || !idx || !tmp || !result.components) {
    st = cc_no_memory();
    goto done;
  }
  for (i = 0; i < rank * rank; ++i) sum[i] = 0;
  for (mask = 1; mask < subsets; ++mask) {
    datamunge_stats_ClusterCovarianceComponent* comp = &result.components[result.ncomponents++];
    size_t nd = 0, ngroups = 0, start;
    long double multiplier;
    memset(comp, 0, sizeof *comp);
    comp->dimensions = (size_t*)datamunge_alloc(ndims * sizeof(size_t));
    if (!comp->dimensions) {
      st = cc_no_memory();
      goto done;
    }
    for (j = 0; j < ndims; ++j)
      if ((mask >> j) & 1) comp->dimensions[nd++] = j;
    comp->ndimensions = nd;

    for (i = 0; i < n; ++i) idx[i] = i;
    cc_sort_rows(idx, tmp, n, labels, comp->dimensions, nd);
    for (i = 0; i < n; ++i)
      if (i == 0 || !cc_key_equal(labels, comp->dimensions, nd, idx[i - 1], idx[i])) ++ngroups;

    multiplier = cc_popcount(mask) % 2 == 0 ? -1 : 1;
    if (finite_sample_adjustment) {
      if (ngroups < 2) {
        st = datamunge_error(DATAMUNGE_DOMAIN_ERROR,
                             "LM cluster covariance: adjusted components need at least two groups");
        goto done;
      }
      multiplier *= (long double)ngroups / (ngroups - 1) * (long double)(n - 1) / residual_df;
    }
    comp->multiplier = (double)multiplier;
    comp->groups = (datamunge_stats_ClusterCovarianceGroup*)datamunge_alloc(
        (ngroups ? ngroups : 1) * sizeof(datamunge_stats_ClusterCovarianceGroup));
    totals = (long double*)datamunge_alloc((rank ? rank : 1) * sizeof(long double));
    if (!comp->groups || !totals) {
      st = cc_no_memory();
      goto done;
    }
    for (start = 0; start < n;) {
      datamunge_stats_ClusterCovarianceGroup* group = &comp->groups[comp->ngroups];
      size_t end = start + 1, r;
      while (end < n && cc_key_equal(labels, comp->dimensions, nd, idx[start], idx[end])) ++end;
      group->labels = (int64_t*)datamunge_alloc((nd ? nd : 1) * sizeof(int64_t));
      if (!group->labels) {
        st = cc_no_memory();
        goto done;
      }
      ++comp->ngroups;
      for (j = 0; j < nd; ++j) group->labels[j] = labels[comp->dimensions[j]][idx[start]];
      group->observations = end - start;
      for (j = 0; j < rank; ++j) totals[j] = 0;
      for (r = start; r < end; ++r) /* rows ascending within the group (stable sort) */
        for (j = 0; j < rank; ++j) totals[j] += scores[idx[r] * rank + j];
      cc_add_cross_product(sum, rank, totals, totals, multiplier);
      start = end;
    }
    datamunge_free(totals);
    totals = NULL;
  }
  result.covariance = (double*)datamunge_alloc((rank ? rank * rank : 1) * sizeof(double));
  if (!result.covariance) {
    st = cc_no_memory();
    goto done;
  }
  for (i = 0; i < rank; ++i)
    for (j = 0; j <= i; ++j) {
      const long double value = sum[i * rank + j];
      if (!isfinite(value) || fabsl(value) > DBL_MAX) {
        st = datamunge_error(DATAMUNGE_OVERFLOW, "LM covariance: entry exceeds finite double range");
        goto done;
      }
      result.covariance[i * rank + j] = result.covariance[j * rank + i] = (double)value;
    }
done:
  datamunge_free(sum);
  datamunge_free(totals);
  datamunge_free(idx);
  datamunge_free(tmp);
  if (st != DATAMUNGE_OK) {
    datamunge_stats_ClusterCovarianceResult_free(&result);
    return st;
  }
  *out = result;
  return DATAMUNGE_OK;
}
