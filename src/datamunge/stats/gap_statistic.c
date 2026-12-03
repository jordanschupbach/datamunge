/** @file gap_statistic.c
 *  @brief Reference-box simulation and scale-stable within-cluster dispersion (see
 *         gap_statistic.h). */
#include <datamunge/stats/gap_statistic.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/view.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/random/random.h>

#include "clustering_kmeans_detail.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

datamunge_stats_GapStatisticOptions datamunge_stats_GapStatisticOptions_default(void) {
  datamunge_stats_GapStatisticOptions o;
  o.max_clusters = 8;
  o.reference_samples = 50;
  o.seed = 1;
  o.reference = DATAMUNGE_STATS_GAP_REFERENCE_PRINCIPAL_COMPONENT_BOX;
  return o;
}

void datamunge_stats_GapStatisticResult_free(datamunge_stats_GapStatisticResult* result) {
  if (!result) return;
  datamunge_free(result->entries);
  memset(result, 0, sizeof *result);
}

/** @brief The shared out-of-memory error. */
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "gap statistic: out of memory"); }

/** @brief Ascending size_t order for qsort (the distinct sorted labels are unique). */
static int compare_size(const void* a, const void* b) {
  const size_t x = *(const size_t*)a, y = *(const size_t*)b;
  return (x > y) - (x < y);
}

/** @brief Stable running mean and centered sum of squares of simulated log dispersions. */
typedef struct Moments {
  size_t count;        /**< Values received. */
  long double mean;    /**< Arithmetic mean. */
  long double squared; /**< Sum of squared deviations from the mean. */
} Moments;

/** @brief Incorporates one value. */
static void moments_add(Moments* m, long double value) {
  const long double delta = value - m->mean;
  m->mean += delta / ++m->count;
  m->squared += delta * (value - m->mean);
}

/** @brief Scratch shared by the dispersion evaluations of one dataset size. */
typedef struct Work {
  size_t n, d;           /**< Dataset shape. */
  long double* values;   /**< n x d scaled values. */
  size_t* labels;        /**< n labels. */
  size_t* distinct;      /**< Sorted distinct labels (n). */
  long double* centers;  /**< max_clusters x d running means. */
  size_t* counts;        /**< max_clusters member counts. */
} Work;

/** @brief Log SSE of a complete partition (cluster means of the actual assignments), in the
 *         original units: log(total) + 2 log(scale). */
static datamunge_status dispersion(Work* w, long double scale, size_t produced, size_t k, long double* out) {
  const size_t n = w->n, d = w->d;
  size_t unique = 0;
  long double total = 0;
  if (produced != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gap statistic: partition size does not match observations");
  memcpy(w->distinct, w->labels, n * sizeof(size_t));
  qsort(w->distinct, n, sizeof(size_t), compare_size);
  for (size_t i = 0; i < n; ++i)
    if (i == 0 || w->distinct[i] != w->distinct[unique - 1]) w->distinct[unique++] = w->distinct[i];
  if (unique != k)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR,
                           "gap statistic: partition must contain the requested number of nonempty clusters");
  for (size_t t = 0; t < k * d; ++t) w->centers[t] = 0;
  for (size_t c = 0; c < k; ++c) w->counts[c] = 0;
  for (size_t i = 0; i < n; ++i) {
    /* lower_bound of the label among the distinct values. */
    size_t lo = 0, hi = k;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (w->distinct[mid] < w->labels[i])
        lo = mid + 1;
      else
        hi = mid;
    }
    ++w->counts[lo];
    for (size_t j = 0; j < d; ++j) {
      long double* center = &w->centers[lo * d + j];
      const long double x = w->values[i * d + j];
      const long double delta = x - *center;
      *center += delta / w->counts[lo];
      total += delta * (x - *center);
    }
  }
  if (!(total > 0))
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "gap statistic: within-cluster dispersion must be positive");
  *out = logl(total) + 2 * logl(scale);
  return DATAMUNGE_OK;
}

/** @brief Evaluates k = 1..maximum on one dataset; scores has room for @p maximum values. */
static datamunge_status evaluate(const double* data, Work* w, datamunge_stats_GapPartitioner partition, void* user,
                                 size_t maximum, long double* scores) {
  long double scale = 0;
  datamunge_stats_detail_scale_clustering_data(data, w->n, w->d, w->values, &scale);
  for (size_t i = 0; i < w->n; ++i) w->labels[i] = 0;
  DATAMUNGE_TRY(dispersion(w, scale, w->n, 1, &scores[0]));
  for (size_t k = 2; k <= maximum; ++k) {
    size_t produced = 0;
    DATAMUNGE_TRY(partition(user, data, w->n, w->d, k, w->labels, &produced));
    DATAMUNGE_TRY(dispersion(w, scale, produced, k, &scores[k - 1]));
  }
  return DATAMUNGE_OK;
}

/** @brief Reference ranges, centering offsets and optional principal axes. */
typedef struct Box {
  size_t dims;         /**< Sampled axes (rank, or d for the axis-aligned box). */
  long double* lower;  /**< Minimum along each sampled axis. */
  long double* upper;  /**< Maximum along each sampled axis. */
  long double* center; /**< Centering offset in normalized coordinates (d). */
  long double* axes;   /**< d x dims principal axes, NULL for the axis-aligned box. */
} Box;

/** @brief Releases the box arrays. */
static void box_free(Box* box) {
  datamunge_free(box->lower);
  datamunge_free(box->upper);
  datamunge_free(box->center);
  datamunge_free(box->axes);
}

/** @brief Reads coordinate bounds of the n x d scaled @p data (modified), using a thin SVD for
 *         the principal-component box. */
static datamunge_status reference_box(long double* data, size_t n, size_t d, int reference, Box* box) {
  long double* rotated = NULL;
  const long double* bounds = data;
  datamunge_status st = DATAMUNGE_OK;
  memset(box, 0, sizeof *box);
  box->center = (long double*)datamunge_calloc(d, sizeof(long double));
  if (!box->center) return no_memory();
  box->dims = d;
  if (reference == DATAMUNGE_STATS_GAP_REFERENCE_PRINCIPAL_COMPONENT_BOX) {
    const size_t k = n < d ? n : d;
    long double *U = NULL, *s = NULL, *V = NULL;
    datamunge_linalg_SVDInfo info;
    size_t rank;
    const long double cutoff = (long double)(n < d ? d : n) * DBL_EPSILON;
    for (size_t j = 0; j < d; ++j) {
      for (size_t i = 0; i < n; ++i) box->center[j] += data[i * d + j] / n;
      for (size_t i = 0; i < n; ++i) data[i * d + j] -= box->center[j];
    }
    U = (long double*)datamunge_alloc((n * k != 0 ? n * k : 1) * sizeof(long double));
    s = (long double*)datamunge_alloc((k ? k : 1) * sizeof(long double));
    V = (long double*)datamunge_alloc((d * k != 0 ? d * k : 1) * sizeof(long double));
    if (!U || !s || !V) {
      st = no_memory();
      goto svd_done;
    }
    st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(data, n, d), cutoff, 60, datamunge_mat_ld_of(U, n, k), s,
                                 datamunge_mat_ld_of(V, d, k), &info);
    if (st != DATAMUNGE_OK) goto svd_done;
    if (!info.converged) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "gap statistic: reference principal axes did not converge");
      goto svd_done;
    }
    rank = datamunge_linalg_SVDDecomposition_rank_ld(s, k, n, d, cutoff);
    if (rank == 0) {
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "gap statistic: observations have zero dispersion");
      goto svd_done;
    }
    box->axes = (long double*)datamunge_alloc(d * rank * sizeof(long double));
    rotated = (long double*)datamunge_alloc(n * rank * sizeof(long double));
    if (!box->axes || !rotated) {
      st = no_memory();
      goto svd_done;
    }
    for (size_t j = 0; j < d; ++j)
      for (size_t c = 0; c < rank; ++c) box->axes[j * rank + c] = V[j * k + c];
    st = datamunge_linalg_dense_matmul_ld(datamunge_cmat_ld_of(data, n, d), datamunge_cmat_ld_of(box->axes, d, rank),
                                          datamunge_mat_ld_of(rotated, n, rank));
    box->dims = rank;
    bounds = rotated;
  svd_done:
    datamunge_free(U);
    datamunge_free(s);
    datamunge_free(V);
    if (st != DATAMUNGE_OK) {
      datamunge_free(rotated);
      box_free(box);
      return st;
    }
  }
  box->lower = (long double*)datamunge_alloc(box->dims * sizeof(long double));
  box->upper = (long double*)datamunge_alloc(box->dims * sizeof(long double));
  if (!box->lower || !box->upper) {
    datamunge_free(rotated);
    box_free(box);
    return no_memory();
  }
  for (size_t j = 0; j < box->dims; ++j) box->lower[j] = box->upper[j] = bounds[j];
  for (size_t j = 0; j < box->dims; ++j)
    for (size_t i = 1; i < n; ++i) {
      const long double v = bounds[i * box->dims + j];
      box->lower[j] = v < box->lower[j] ? v : box->lower[j]; /* std::min(lower, v) */
      box->upper[j] = box->upper[j] < v ? v : box->upper[j]; /* std::max(upper, v) */
    }
  datamunge_free(rotated);
  return DATAMUNGE_OK;
}

/** @brief Monotone, exact-at-endpoints linear interpolation a + t (b - a), implemented from the
 *         reference algorithm of P0811R3 ("Well-behaved interpolation for numbers and pointers"). */
static long double lerp_ld(long double a, long double b, long double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  {
    const long double x = a + t * (b - a);
    if ((t > 1) == (b > a)) return b < x ? x : b; /* max(b, x) */
    return x < b ? x : b;                         /* min(b, x) */
  }
}

/** @brief Samples the reference box and restores the feature coordinates (n x d into @p sample). */
static datamunge_status sample_box(const Box* box, const double* original, size_t n, size_t d, long double scale,
                                   datamunge_random_MersenneTwister64* random, long double* rotated, double* sample) {
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < box->dims; ++j) {
      const long double uniform = (long double)(datamunge_random_MersenneTwister64_next(random) >> 11) * 0x1p-53L;
      rotated[j] = lerp_ld(box->lower[j], box->upper[j], uniform);
    }
    for (size_t j = 0; j < d; ++j) {
      long double value = box->center[j];
      if (!box->axes)
        value = rotated[j];
      else
        for (size_t c = 0; c < box->dims; ++c) value += box->axes[j * box->dims + c] * rotated[c];
      value = fmal(value, scale, (long double)original[j]);
      if (fabsl(value) > DBL_MAX)
        return datamunge_error(DATAMUNGE_OVERFLOW, "gap statistic: sampled feature exceeds finite double range");
      sample[i * d + j] = (double)value;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_gap_statistic(const double* observations, size_t rows, size_t cols,
                                               datamunge_stats_GapPartitioner partition, void* user,
                                               const datamunge_stats_GapStatisticOptions* options,
                                               datamunge_stats_GapStatisticResult* out) {
  const size_t n = rows, d = cols;
  const size_t maximum = options->max_clusters;
  Work w;
  Box box;
  int have_box = 0;
  long double *observed = NULL, *scores = NULL, *rotated = NULL, scale = 0;
  double* sample = NULL;
  Moments* reference = NULL;
  datamunge_stats_GapStatisticResult result;
  datamunge_random_MersenneTwister64 random;
  datamunge_status st = DATAMUNGE_OK;
  memset(out, 0, sizeof *out);
  memset(&w, 0, sizeof w);
  memset(&result, 0, sizeof result);
  {
    int finite = 1;
    if (rows >= 2 && cols != 0)
      for (size_t t = 0; t < n * d; ++t)
        if (!isfinite(observations[t])) {
          finite = 0;
          break;
        }
    if (rows < 2 || cols == 0 || !partition || maximum == 0 || maximum >= rows || options->reference_samples < 2 ||
        (options->reference != DATAMUNGE_STATS_GAP_REFERENCE_PRINCIPAL_COMPONENT_BOX &&
         options->reference != DATAMUNGE_STATS_GAP_REFERENCE_AXIS_ALIGNED_BOX) ||
        !finite)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "gap statistic: invalid observations, partitioner or simulation controls");
  }
  w.n = n;
  w.d = d;
  w.values = (long double*)datamunge_alloc(n * d * sizeof(long double));
  w.labels = (size_t*)datamunge_alloc(n * sizeof(size_t));
  w.distinct = (size_t*)datamunge_alloc(n * sizeof(size_t));
  w.centers = (long double*)datamunge_alloc(maximum * d * sizeof(long double));
  w.counts = (size_t*)datamunge_alloc(maximum * sizeof(size_t));
  observed = (long double*)datamunge_alloc(maximum * sizeof(long double));
  scores = (long double*)datamunge_alloc(maximum * sizeof(long double));
  rotated = (long double*)datamunge_alloc(d * sizeof(long double));
  sample = (double*)datamunge_alloc(n * d * sizeof(double));
  reference = (Moments*)datamunge_calloc(maximum, sizeof(Moments));
  if (!w.values || !w.labels || !w.distinct || !w.centers || !w.counts || !observed || !scores || !rotated ||
      !sample || !reference) {
    st = no_memory();
    goto done;
  }
  st = evaluate(observations, &w, partition, user, maximum, observed);
  if (st != DATAMUNGE_OK) goto done;
  datamunge_stats_detail_scale_clustering_data(observations, n, d, w.values, &scale);
  st = reference_box(w.values, n, d, options->reference, &box);
  if (st != DATAMUNGE_OK) goto done;
  have_box = 1;
  datamunge_random_MersenneTwister64_seed(&random, options->seed);
  for (size_t b = 0; b < options->reference_samples; ++b) {
    st = sample_box(&box, observations, n, d, scale, &random, rotated, sample);
    if (st != DATAMUNGE_OK) goto done;
    st = evaluate(sample, &w, partition, user, maximum, scores);
    if (st != DATAMUNGE_OK) goto done;
    for (size_t k = 0; k < maximum; ++k) moments_add(&reference[k], scores[k]);
  }

  result.entries = (datamunge_stats_GapStatisticEntry*)datamunge_alloc(maximum * sizeof *result.entries);
  if (!result.entries) {
    st = no_memory();
    goto done;
  }
  result.count = maximum;
  result.selected_clusters = maximum;
  for (size_t i = 0; i < maximum; ++i) {
    const Moments* m = &reference[i];
    const long double kept = 0.0L < m->squared ? m->squared : 0.0L; /* std::max(0.0L, squared) */
    const long double error = sqrtl(kept / (m->count - 1) * (1 + 1.0L / m->count));
    datamunge_stats_GapStatisticEntry* e = &result.entries[i];
    e->clusters = i + 1;
    e->log_dispersion = (double)observed[i];
    e->reference_mean_log_dispersion = (double)m->mean;
    e->gap = (double)(m->mean - observed[i]);
    e->simulation_error = (double)error;
  }
  for (size_t i = 1; i < result.count; ++i) {
    const datamunge_stats_GapStatisticEntry* next = &result.entries[i];
    if (result.entries[i - 1].gap >= next->gap - next->simulation_error) {
      result.selected_clusters = i;
      break;
    }
  }
  *out = result;
done:
  if (have_box) box_free(&box);
  datamunge_free(w.values);
  datamunge_free(w.labels);
  datamunge_free(w.distinct);
  datamunge_free(w.centers);
  datamunge_free(w.counts);
  datamunge_free(observed);
  datamunge_free(scores);
  datamunge_free(rotated);
  datamunge_free(sample);
  datamunge_free(reference);
  return st;
}

/** @brief K-means partitioner state. */
typedef struct KMeansPartition {
  datamunge_stats_KMeansOptions controls; /**< K-means settings. */
} KMeansPartition;

/** @brief Scales the dataset to its first row and runs matrix k-means. */
static datamunge_status kmeans_partition(void* user, const double* observations, size_t rows, size_t cols,
                                         size_t clusters, size_t* labels, size_t* count) {
  const KMeansPartition* p = (const KMeansPartition*)user;
  const size_t cells = rows * cols;
  long double* values = (long double*)datamunge_alloc((cells ? cells : 1) * sizeof(long double));
  long double scale = 0;
  size_t* result = NULL;
  size_t produced = 0;
  datamunge_status st;
  if (!values) return no_memory();
  datamunge_stats_detail_scale_clustering_data(observations, rows, cols, values, &scale);
  st = datamunge_stats_detail_matrix_kmeans(values, rows, cols, scale, clusters, p->controls, &result, &produced);
  datamunge_free(values);
  if (st == DATAMUNGE_OK) {
    const size_t copy = produced < rows ? produced : rows;
    if (copy) memcpy(labels, result, copy * sizeof(size_t));
    *count = produced;
  }
  datamunge_free(result);
  return st;
}

datamunge_status datamunge_stats_gap_statistic_kmeans(const double* observations, size_t rows, size_t cols,
                                                      const datamunge_stats_GapStatisticOptions* options,
                                                      const datamunge_stats_KMeansOptions* clustering,
                                                      datamunge_stats_GapStatisticResult* out) {
  KMeansPartition p;
  if (clustering->n_init == 0 || clustering->max_iterations == 0 || !(clustering->tolerance > 0) ||
      !isfinite(clustering->tolerance)) {
    memset(out, 0, sizeof *out);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gap statistic: invalid k-means controls");
  }
  p.controls = *clustering;
  return datamunge_stats_gap_statistic(observations, rows, cols, kmeans_partition, &p, options, out);
}
