/** @file pairwise_test.c
 *  @brief Pairwise t tests over every pair of groups, with p-value adjustment.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/pairwise_test.h>
#include <datamunge/stats/t_test.h>
#include <math.h>

datamunge_status datamunge_stats_pairwise_t_test_groups(const double* const* samples, const size_t* sizes, size_t k,
                                                       datamunge_stats_PAdjustMethod method, int pool_sd,
                                                       datamunge_stats_Alternative alternative,
                                                       const datamunge_stats_PairwiseTTestColumns* out) {
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  if (k < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pairwise_t_test: need at least two groups");
  size_t total = 0;
  for (size_t g = 0; g < k; ++g) {
    DATAMUNGE_TRY(datamunge_stats_detail_check_sample(samples[g], sizes[g], 1));
    total += sizes[g];
  }

  long double* means = (long double*)datamunge_alloc(k * sizeof(long double));
  if (!means) return datamunge_error(DATAMUNGE_NO_MEMORY, "pairwise_t_test: out of memory");
  long double within_ss = 0;
  for (size_t g = 0; g < k; ++g) {
    means[g] = 0;
    for (size_t i = 0; i < sizes[g]; ++i) means[g] += (long double)samples[g][i] / sizes[g];
    for (size_t i = 0; i < sizes[g]; ++i) {
      const double v = samples[g][i];
      within_ss += (v - means[g]) * (v - means[g]);
    }
  }
  const double pooled_df = (double)total - (double)k;
  double pooled_var = 0;
  datamunge_status st = DATAMUNGE_OK;
  if (pool_sd) {
    if (!(pooled_df > 0)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pairwise_t_test: no residual degrees of freedom");
      goto done;
    }
    pooled_var = (double)(within_ss / pooled_df);
    if (!(pooled_var > 0) || !isfinite(pooled_var)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pairwise_t_test: pooled variance must be positive and finite");
      goto done;
    }
  }

  size_t row = 0;
  for (size_t i = 0; i < k; ++i)
    for (size_t j = i + 1; j < k; ++j, ++row) {
      if (pool_sd) {
        const double diff = (double)(means[j] - means[i]);
        const double se = sqrt(pooled_var * (1.0 / sizes[i] + 1.0 / sizes[j]));
        const double t = diff / se;
        double p = 0;
        st = datamunge_stats_detail_student_test_p(t, pooled_df, alternative, &p);
        if (st != DATAMUNGE_OK) goto done;
        out->estimate[row] = diff;
        out->statistic[row] = t;
        out->df[row] = pooled_df;
        out->p_value[row] = p;
      } else {
        datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
        st = datamunge_stats_t_test_two_sample(samples[j], sizes[j], samples[i], sizes[i], 0, alternative, 0.95, &r);
        if (st == DATAMUNGE_OK) {
          out->estimate[row] = r.estimate1 - r.estimate2;
          out->statistic[row] = r.statistic;
          out->df[row] = r.parameter1;
          out->p_value[row] = r.p_value;
        }
        datamunge_stats_HypothesisTestResult_clear(&r);
        if (st != DATAMUNGE_OK) goto done;
      }
    }
  st = datamunge_stats_p_adjust(out->p_value, row, method, out->p_adjusted);
done:
  datamunge_free(means);
  return st;
}
