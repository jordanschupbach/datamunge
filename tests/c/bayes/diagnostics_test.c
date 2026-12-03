/** @file diagnostics_test.c
 *  @brief C tests for datamunge/bayes/diagnostics.h: closed-form values, invariants and errors. */
#include <datamunge/base/alloc.h>
#include <datamunge/bayes/diagnostics.h>

#include "../check.h"

static void test_draws(void) {
  const double r0[] = {1, 2}, r1[] = {3, 6}, r2[] = {5};
  const double* rows[] = {r0, r1, r2};
  const size_t sizes[] = {2, 2, 1};
  double col[3] = {0};
  CHECK_OK(datamunge_bayes_draws_of(rows, sizes, 2, 1, col));
  CHECK(col[0] == 2 && col[1] == 6);
  CHECK_STATUS(datamunge_bayes_draws_of(rows, sizes, 3, 1, col), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "vector::_M_range_check: __n (which is 1) >= this->size() (which is 1)");

  double mean[2];
  CHECK_OK(datamunge_bayes_draws_mean(rows, sizes, 2, mean));
  CHECK(mean[0] == 2 && mean[1] == 4);
  CHECK_STATUS(datamunge_bayes_draws_mean(rows, sizes, 0, mean), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "draws_mean: no draws");
  CHECK_STATUS(datamunge_bayes_draws_mean(rows, sizes, 3, mean), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "draws_mean: ragged draws");

  double* cov = NULL;
  size_t d = 0;
  CHECK_OK(datamunge_bayes_draws_covariance(rows, sizes, 2, &cov, &d));
  CHECK(d == 2 && cov && cov[0] == 2 && cov[1] == 4 && cov[2] == 4 && cov[3] == 8);
  datamunge_free(cov);
  CHECK_STATUS(datamunge_bayes_draws_covariance(rows, sizes, 1, &cov, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "draws_covariance: need at least 2 draws");
  CHECK(cov == NULL && d == 0);
}

static void test_ess_and_rhat(void) {
  const double c0[] = {7, 7, 7, 7, 7}, c1[] = {7, 7, 7, 7, 7};
  const double* rows[] = {c0, c1};
  const size_t sizes[] = {5, 5};
  double v = 0;
  CHECK_OK(datamunge_bayes_effective_sample_size(rows, sizes, 2, &v));
  CHECK(v == 10.0);
  CHECK_OK(datamunge_bayes_split_rhat(rows, sizes, 2, &v));
  CHECK(v == 1.0);

  CHECK_STATUS(datamunge_bayes_effective_sample_size(rows, sizes, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "effective_sample_size: no chains");
  const size_t short_sizes[] = {3, 3};
  CHECK_STATUS(datamunge_bayes_split_rhat(rows, short_sizes, 2, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "split_rhat: chains need at least 4 draws");
  const size_t ragged[] = {5, 4};
  CHECK_STATUS(datamunge_bayes_split_rhat(rows, ragged, 2, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "split_rhat: chains differ in length");

  /* Alternating chain: the first pair sum is zero, so tau is floored at 1 / log10(MN). */
  const double a[] = {1, -1, 1, -1, 1, -1, 1, -1};
  const double* alt[] = {a};
  const size_t n8[] = {8};
  CHECK_OK(datamunge_bayes_effective_sample_size(alt, n8, 1, &v));
  CHECK(v == 8.0 / (1.0 / log10(8.0)));

  /* Separated chains have a large split R-hat. */
  const double s0[] = {0, 0.1, 0.2, 0.1, 0, 0.1}, s1[] = {10, 10.1, 10.2, 10.1, 10, 10.1};
  const double* sep[] = {s0, s1};
  const size_t n6[] = {6, 6};
  CHECK_OK(datamunge_bayes_split_rhat(sep, n6, 2, &v));
  CHECK(v > 10);
}

static void test_rank_normalized(void) {
  const double a[] = {1, 2, 3, 4}, b[] = {4, 3, 2, 1};
  const double* rows[] = {a, b};
  const size_t sizes[] = {4, 4};
  datamunge_bayes_RankNormalizedRhat r;
  CHECK_OK(datamunge_bayes_rank_normalized_rhat(rows, sizes, 2, &r));
  CHECK_NEAR(r.maximum, 1.619, 5e-4);
  CHECK(r.maximum == (r.rank_normalized < r.folded ? r.folded : r.rank_normalized));

  const double z[] = {0, 0, 0, 0}, o[] = {1, 1, 1, 1};
  const double* sep[] = {z, o};
  CHECK_OK(datamunge_bayes_rank_normalized_rhat(sep, sizes, 2, &r));
  CHECK(isinf(r.rank_normalized));

  const double* same[] = {z, z};
  CHECK_OK(datamunge_bayes_rank_normalized_rhat(same, sizes, 2, &r));
  CHECK(isnan(r.rank_normalized) && isnan(r.maximum));

  const double bad[] = {1, NAN, 3, 4};
  const double* nan_rows[] = {bad};
  CHECK_STATUS(datamunge_bayes_rank_normalized_rhat(nan_rows, sizes, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rank_normalized_rhat: draws must be finite");
}

static void test_bulk_tail(void) {
  const double a[] = {1, 2, 3, 4, 5, 6};
  const double* rows[] = {a};
  const size_t sizes[] = {6};
  datamunge_bayes_BulkTailEffectiveSampleSize r;
  CHECK_OK(datamunge_bayes_bulk_tail_effective_sample_size(rows, sizes, 1, 0.05, &r));
  CHECK_NEAR(r.bulk, 4.669, 5e-4);
  CHECK(r.tail == (r.upper_tail < r.lower_tail ? r.upper_tail : r.lower_tail));
  CHECK_STATUS(datamunge_bayes_bulk_tail_effective_sample_size(rows, sizes, 1, 0.5, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bulk_tail_effective_sample_size: tail probability must be in (0, 0.5)");
  const size_t five[] = {5};
  CHECK_STATUS(datamunge_bayes_bulk_tail_effective_sample_size(rows, five, 1, 0.1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bulk_tail_effective_sample_size: chains need at least 6 draws");

  /* Long chains take the FFT autocovariance path; a deterministic irrational rotation mixes well. */
  enum { N = 1000 };
  static double l0[N], l1[N];
  for (int i = 0; i < N; ++i) {
    l0[i] = fmod(i * 0.6180339887498949, 1.0);
    l1[i] = fmod(i * 0.4142135623730951 + 0.3, 1.0);
  }
  const double* longs[] = {l0, l1};
  const size_t nl[] = {N, N};
  CHECK_OK(datamunge_bayes_bulk_tail_effective_sample_size(longs, nl, 2, 0.1, &r));
  CHECK(isfinite(r.bulk) && r.bulk > 0 && isfinite(r.tail) && r.tail > 0);
}

static void test_quantile_local(void) {
  const double a[] = {1, 4, 2, 8, 5, 7, 3, 6}, b[] = {3, 6, 0, 9, 2, 4, 8, 1};
  const double* rows[] = {a, b};
  const size_t sizes[] = {8, 8};
  double v = 0;
  CHECK_OK(datamunge_bayes_quantile_effective_sample_size(rows, sizes, 2, 0.5, &v));
  CHECK(v > 0);
  CHECK_OK(datamunge_bayes_local_effective_sample_size(rows, sizes, 2, 0.25, 0.75, &v));
  CHECK(v > 0);
  /* Indicator of everything is constant: the total draw count. */
  CHECK_OK(datamunge_bayes_local_effective_sample_size(rows, sizes, 2, 0.0, 1.0, &v));
  CHECK(v == 16);
  CHECK_STATUS(datamunge_bayes_quantile_effective_sample_size(rows, sizes, 2, 1.0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "quantile_effective_sample_size: p must be in (0, 1)");
  CHECK_STATUS(datamunge_bayes_local_effective_sample_size(rows, sizes, 2, 0.5, 0.5, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "local_effective_sample_size: need 0 <= p1 < p2 <= 1");
  /* Split halves of 3 draws are too short for the indicator ESS. */
  const size_t six[] = {6, 6};
  CHECK_STATUS(datamunge_bayes_quantile_effective_sample_size(rows, six, 2, 0.5, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "effective_sample_size: chains need at least 4 draws");
}

static void test_bfmi_summary_histogram(void) {
  const double e[] = {1, 2, 3, 4};
  double v = 0;
  CHECK_OK(datamunge_bayes_energy_bfmi(e, 4, &v));
  CHECK_NEAR(v, 0.6, 1e-15);
  CHECK_STATUS(datamunge_bayes_energy_bfmi(e, 1, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "energy_bfmi: need at least 2 energies");
  const double c[] = {2, 2, 2};
  CHECK_STATUS(datamunge_bayes_energy_bfmi(c, 3, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "energy_bfmi: energy is constant");

  const double a[] = {1, 2, 3, 4}, b[] = {5, 6, 7, 8};
  const double* rows[] = {a, b};
  const size_t sizes[] = {4, 4};
  datamunge_bayes_PosteriorSummary s;
  CHECK_OK(datamunge_bayes_summarize_draws(rows, sizes, 2, &s));
  CHECK(s.mean == 4.5 && s.q50 == 4.5);
  CHECK_NEAR(s.q05, 1.35, 1e-14);
  CHECK_NEAR(s.q95, 7.65, 1e-14);
  CHECK_NEAR(s.sd, sqrt(6.0), 1e-14);
  CHECK_NEAR(s.mcse, s.sd / sqrt(s.ess), 0);
  CHECK(s.rhat > 1);
  CHECK_STATUS(datamunge_bayes_summarize_draws(rows, sizes, 0, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "summarize_draws: no chains");

  const double d[] = {0.25, 0.75, 2};
  datamunge_bayes_DensityHistogram h;
  CHECK_OK(datamunge_bayes_posterior_histogram(d, 3, 0, 1, 2, &h));
  CHECK(h.bins == 2 && h.width == 0.5 && h.centers[0] == 0.25 && h.centers[1] == 0.75);
  CHECK_NEAR(h.density[0], 2.0 / 3.0, 1e-15);
  CHECK_NEAR(h.density[1], 2.0 / 3.0, 1e-15);
  datamunge_bayes_DensityHistogram_free(&h);
  CHECK(h.centers == NULL);
  datamunge_bayes_DensityHistogram_free(NULL);
  CHECK_STATUS(datamunge_bayes_posterior_histogram(d, 3, 1, 1, 2, &h), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "posterior_histogram: need draws, hi > lo and bins >= 1");
  CHECK_STATUS(datamunge_bayes_posterior_histogram(d, 3, 0, 1, (size_t)-1, &h), DATAMUNGE_LENGTH_ERROR);
}

static void test_waic_hdi(void) {
  const double r0[] = {-1, -3}, r1[] = {-1, -3};
  const double* rows[] = {r0, r1};
  const size_t sizes[] = {2, 2};
  datamunge_bayes_WaicResult w;
  CHECK_OK(datamunge_bayes_waic(rows, sizes, 2, &w));
  CHECK(w.elpd == -4 && w.waic == 8 && w.pointwise_size == 2 && w.pointwise[0].effective_parameters == 0);
  datamunge_bayes_WaicResult_free(&w);
  CHECK(w.pointwise == NULL);

  const double s0[] = {-1000}, s1[] = {-1002};
  const double* srows[] = {s0, s1};
  const size_t one[] = {1, 1};
  CHECK_OK(datamunge_bayes_waic(srows, one, 2, &w));
  CHECK_NEAR(w.effective_parameters, 2.0, 1e-12);
  CHECK_NEAR(w.waic, 2005.132, 5e-4);
  datamunge_bayes_WaicResult_free(&w);

  CHECK_STATUS(datamunge_bayes_waic(rows, sizes, 1, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "waic: need at least two draws and one observation");
  const size_t ragged[] = {2, 1};
  CHECK_STATUS(datamunge_bayes_waic(rows, ragged, 2, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "waic: log likelihood rows must have equal length");
  const double h0[] = {1e308, -1e308}, h1[] = {1e308, 1e308};
  const double* hrows[] = {h0, h1};
  CHECK_STATUS(datamunge_bayes_waic(hrows, sizes, 2, &w), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "waic: score exceeds double range");
  CHECK(w.pointwise == NULL);

  const double x[] = {5, 1.3, 0, 1.1, 1.2, 1};
  double out[2];
  CHECK_OK(datamunge_bayes_highest_density_interval(x, 6, 0.6, out));
  CHECK(out[0] == 1 && out[1] == 1.3);
  CHECK(x[0] == 5); /* input untouched */
  CHECK_STATUS(datamunge_bayes_highest_density_interval(x, 1, 0.6, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "highest_density_interval: need at least 2 draws");
  CHECK_STATUS(datamunge_bayes_highest_density_interval(x, 6, 1, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "highest_density_interval: mass must be in (0, 1)");
  const double y[] = {1, INFINITY};
  CHECK_STATUS(datamunge_bayes_highest_density_interval(y, 2, 0.5, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "highest_density_interval: draws must be finite");
}

int main(void) {
  test_draws();
  test_ess_and_rhat();
  test_rank_normalized();
  test_bulk_tail();
  test_quantile_local();
  test_bfmi_summary_histogram();
  test_waic_hdi();
  return check_finish();
}
