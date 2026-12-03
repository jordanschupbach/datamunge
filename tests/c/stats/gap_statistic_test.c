/** @file gap_statistic_test.c
 *  @brief C tests for datamunge/stats/gap_statistic.h. */
#include "../check.h"

#include <datamunge/stats/gap_statistic.h>

#include <math.h>

/** @brief Splits rows into @p clusters blocks of consecutive (sorted-by-value) rows. */
static datamunge_status blocks(void* user, const double* x, size_t rows, size_t cols, size_t clusters, size_t* labels,
                               size_t* count) {
  (void)user;
  for (size_t i = 0; i < rows; ++i) {
    size_t rank = 0;
    for (size_t j = 0; j < rows; ++j)
      if (x[j * cols] < x[i * cols] || (x[j * cols] == x[i * cols] && j < i)) ++rank;
    labels[i] = rank * clusters / rows;
  }
  *count = rows;
  return DATAMUNGE_OK;
}

/** @brief Returns one label too few. */
static datamunge_status short_labels(void* user, const double* x, size_t rows, size_t cols, size_t clusters,
                                     size_t* labels, size_t* count) {
  (void)user;
  (void)x;
  (void)cols;
  for (size_t i = 0; i < rows; ++i) labels[i] = i % clusters;
  *count = rows - 1;
  return DATAMUNGE_OK;
}

/** @brief Puts every row in one cluster. */
static datamunge_status single(void* user, const double* x, size_t rows, size_t cols, size_t clusters, size_t* labels,
                               size_t* count) {
  (void)user;
  (void)x;
  (void)cols;
  (void)clusters;
  for (size_t i = 0; i < rows; ++i) labels[i] = 4;
  *count = rows;
  return DATAMUNGE_OK;
}

int main(void) {
  /* Two well separated groups on a line plus a small second feature. */
  double x[18 * 2];
  datamunge_stats_GapStatisticOptions o = datamunge_stats_GapStatisticOptions_default();
  datamunge_stats_KMeansOptions k = datamunge_stats_kmeans_defaults();
  datamunge_stats_GapStatisticResult r;
  CHECK(o.max_clusters == 8 && o.reference_samples == 50 && o.seed == 1 &&
        o.reference == DATAMUNGE_STATS_GAP_REFERENCE_PRINCIPAL_COMPONENT_BOX);
  for (int i = 0; i < 18; ++i) {
    x[2 * i] = (i / 9) * 10.0 + (i % 9) * 0.1;
    x[2 * i + 1] = (i % 3) * 0.05;
  }
  o.max_clusters = 5;
  o.reference_samples = 10;
  CHECK_OK(datamunge_stats_gap_statistic_kmeans(x, 18, 2, &o, &k, &r));
  CHECK(r.count == 5);
  CHECK(r.selected_clusters == 2);
  {
    int ok = 1;
    for (size_t i = 0; i < r.count; ++i) {
      const datamunge_stats_GapStatisticEntry* e = &r.entries[i];
      ok &= e->clusters == i + 1 && isfinite(e->log_dispersion) && e->simulation_error >= 0;
      ok &= fabs(e->gap - (e->reference_mean_log_dispersion - e->log_dispersion)) < 1e-12;
    }
    CHECK(ok);
  }
  /* k = 1 dispersion is the total sum of squares about the mean. */
  {
    double mean[2] = {0, 0}, ss = 0;
    for (int i = 0; i < 18; ++i) {
      mean[0] += x[2 * i] / 18;
      mean[1] += x[2 * i + 1] / 18;
    }
    for (int i = 0; i < 18; ++i)
      ss += (x[2 * i] - mean[0]) * (x[2 * i] - mean[0]) + (x[2 * i + 1] - mean[1]) * (x[2 * i + 1] - mean[1]);
    CHECK_NEAR(r.entries[0].log_dispersion, log(ss), 1e-12);
  }
  datamunge_stats_GapStatisticResult_free(&r);
  CHECK(r.entries == NULL && r.count == 0);
  datamunge_stats_GapStatisticResult_free(NULL);

  /* Caller partitioner, axis-aligned box: same seed, same table. */
  o.reference = DATAMUNGE_STATS_GAP_REFERENCE_AXIS_ALIGNED_BOX;
  {
    datamunge_stats_GapStatisticResult r2;
    CHECK_OK(datamunge_stats_gap_statistic(x, 18, 2, blocks, NULL, &o, &r));
    CHECK_OK(datamunge_stats_gap_statistic(x, 18, 2, blocks, NULL, &o, &r2));
    CHECK(r.selected_clusters == 2 && r2.selected_clusters == 2);
    CHECK(r.entries[4].gap == r2.entries[4].gap && r.entries[2].simulation_error == r2.entries[2].simulation_error);
    datamunge_stats_GapStatisticResult_free(&r);
    datamunge_stats_GapStatisticResult_free(&r2);
  }

  /* Errors. */
  CHECK_STATUS(datamunge_stats_gap_statistic(x, 18, 2, NULL, NULL, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gap statistic: invalid observations, partitioner or simulation controls");
  o.max_clusters = 18;
  CHECK_STATUS(datamunge_stats_gap_statistic(x, 18, 2, blocks, NULL, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  o.max_clusters = 3;
  o.reference = 7;
  CHECK_STATUS(datamunge_stats_gap_statistic(x, 18, 2, blocks, NULL, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  o.reference = DATAMUNGE_STATS_GAP_REFERENCE_PRINCIPAL_COMPONENT_BOX;
  o.reference_samples = 1;
  CHECK_STATUS(datamunge_stats_gap_statistic(x, 18, 2, blocks, NULL, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  o.reference_samples = 3;
  CHECK_STATUS(datamunge_stats_gap_statistic(x, 18, 2, short_labels, NULL, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gap statistic: partition size does not match observations");
  CHECK_STATUS(datamunge_stats_gap_statistic(x, 18, 2, single, NULL, &o, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "gap statistic: partition must contain the requested number of nonempty clusters");
  {
    const double same[] = {1, 1, 1, 1};
    CHECK_STATUS(datamunge_stats_gap_statistic(same, 4, 1, blocks, NULL, &o, &r), DATAMUNGE_DOMAIN_ERROR);
    CHECK_STR(datamunge_last_error(), "gap statistic: within-cluster dispersion must be positive");
  }
  {
    const double huge[] = {-1.7e308, -1.6e308, 1.6e308, 1.7e308};
    o.max_clusters = 1;
    o.reference_samples = 2;
    /* Either finite or the documented overflow, never anything else. */
    const datamunge_status st = datamunge_stats_gap_statistic(huge, 4, 1, blocks, NULL, &o, &r);
    CHECK(st == DATAMUNGE_OK || st == DATAMUNGE_OVERFLOW);
    if (st == DATAMUNGE_OK) datamunge_stats_GapStatisticResult_free(&r);
  }
  k.max_iterations = 0;
  CHECK_STATUS(datamunge_stats_gap_statistic_kmeans(x, 18, 2, &o, &k, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gap statistic: invalid k-means controls");
  return check_finish();
}
