/** @file recommendation_metrics.c
 *  @brief Bounded top-k item selection and graded prefix metrics. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/recommendation_metrics.h>

#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

/** @brief Associate an ordered cutoff with its original output column. */
typedef struct Cutoff {
  int k;        /**< Requested depth. */
  size_t index; /**< Position in the caller's cutoff list. */
} Cutoff;

/** @brief Compare cutoffs for a single forward scan through the metric prefixes. */
static int compare_cutoffs(const void* a, const void* b) {
  const int ka = ((const Cutoff*)a)->k, kb = ((const Cutoff*)b)->k;
  return (ka > kb) - (ka < kb);
}

datamunge_status datamunge_nn_recommendation_max_cutoff(const int* cutoffs, size_t count, int64_t* out) {
  if (!cutoffs || !out || !count || count > SIZE_MAX / sizeof *cutoffs)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "recommendation_metrics: invalid shapes or cutoffs");
  int largest = 0;
  for (size_t i = 0; i < count; ++i) {
    if (cutoffs[i] <= 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "recommendation_metrics: invalid shapes or cutoffs");
    if (cutoffs[i] > largest) largest = cutoffs[i];
  }
  *out = largest;
  return DATAMUNGE_OK;
}

/** @brief Compare two items, using the item index to break score ties. */
static bool worse(const double* scores, int64_t a, int64_t b) {
  return scores[a] == scores[b] ? a > b : scores[a] < scores[b];
}

/** @brief Restore a worst-first heap after removing or replacing its root. */
static void sift_worst(const double* scores, int64_t* heap, int64_t count, int64_t root, int64_t item) {
  while (root < count / 2) {
    int64_t child = 2 * root + 1;
    if (child + 1 < count && worse(scores, heap[child + 1], heap[child])) ++child;
    if (!worse(scores, heap[child], item)) break;
    heap[root] = heap[child];
    root = child;
  }
  heap[root] = item;
}

/** @brief Make a heap from the initial items admitted to the ranking. */
static void heapify(const double* scores, int64_t* heap, int64_t count) {
  for (int64_t root = count / 2; root-- > 0;)
    sift_worst(scores, heap, count, root, heap[root]);
}

/** @brief Select at most limit unseen items, sort them, and count the ideal grade frequencies. */
static datamunge_status rank_items(
    const double* score, const double* grade, const double* seen, int64_t items,
    int64_t limit, int64_t* ranked, int64_t* depth, int64_t histogram[31]) {
  int64_t used = 0;
  for (int64_t i = 0; i < items; ++i) {
    const double g = grade[i];
    if (!isfinite(score[i]) || !isfinite(seen[i]) || !(g >= 0.0 && g <= 30.0 && g == floor(g)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "recommendation_metrics: invalid score, grade or mask");
    if (seen[i] != 0.0) continue;
    ++histogram[(int)g];
    if (used < limit) {
      ranked[used++] = i;
      if (used == limit) heapify(score, ranked, used);
    } else if (worse(score, ranked[0], i)) {
      sift_worst(score, ranked, used, 0, i);
    }
  }
  if (used < limit) heapify(score, ranked, used);
  for (int64_t remaining = used; remaining > 1; --remaining) {
    const int64_t last = ranked[remaining - 1];
    ranked[remaining - 1] = ranked[0];
    sift_worst(score, ranked, remaining - 1, 0, last);
  }
  *depth = used;
  return DATAMUNGE_OK;
}

/** @brief Exact gain corresponding to an integer grade between zero and 30. */
static double gain(int grade) {
  return (double)((UINT32_C(1) << grade) - 1u);
}

/** @brief Accumulate per-prefix gains and scatter the requested cutoffs. */
static void score_ranking(
    const double* grades, const int64_t* ranked, int64_t depth, int64_t histogram[31], int ideal,
    const double* discounts, const Cutoff* cutoffs, size_t count, double* metric, double* averages) {
  double dcg = 0.0, idcg = 0.0, reciprocal = 0.0;
  size_t next = 0;
  for (int64_t rank = 0; rank < depth; ++rank) {
    const int g = (int)grades[ranked[rank]];
    while (histogram[ideal] == 0) --ideal;
    --histogram[ideal];
    if (g > 0 && reciprocal == 0.0) reciprocal = 1.0 / ((double)rank + 1.0);
    dcg += gain(g) / discounts[rank];
    idcg += gain(ideal) / discounts[rank];
    while (next < count && (cutoffs[next].k == rank + 1 || rank + 1 == depth)) {
      const size_t i = 3 * cutoffs[next++].index;
      metric[i] = reciprocal > 0.0 ? 1.0 : 0.0;
      metric[i + 1] = dcg / idcg;
      metric[i + 2] = reciprocal;
      averages[i] += metric[i];
      averages[i + 1] += metric[i + 1];
      averages[i + 2] += metric[i + 2];
    }
  }
}

/** @brief Check the addressable storage extent of a packed array. */
static bool fits_extent(uint64_t rows, uint64_t width, size_t element_size) {
  return rows <= INT64_MAX / width && rows <= SIZE_MAX / element_size / width;
}

datamunge_status datamunge_nn_recommendation_metrics(
    const double* scores, const double* grades, const double* seen, int64_t users, int64_t items,
    const int* cutoffs, size_t cutoff_count, int64_t* ranked, double* per_user, double* averages,
    int64_t* eligible_users) {
  if (users < 1 || items < 1 || !scores || !grades || !seen || !ranked || !per_user || !averages || !eligible_users)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "recommendation_metrics: invalid shapes or cutoffs");
  int64_t max_k;
  DATAMUNGE_TRY(datamunge_nn_recommendation_max_cutoff(cutoffs, cutoff_count, &max_k));
  if (!fits_extent((uint64_t)users, (uint64_t)items, sizeof(double)) ||
      !fits_extent((uint64_t)users, (uint64_t)max_k, sizeof(int64_t)) ||
      cutoff_count > SIZE_MAX / sizeof(Cutoff) || cutoff_count > INT64_MAX / 3 ||
      !fits_extent((uint64_t)users, (uint64_t)cutoff_count * 3, sizeof(double)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "recommendation_metrics: buffer extent overflow");

  const int64_t limit = max_k < items ? max_k : items;
  Cutoff local_cutoffs[32];
  double local_discounts[128];
  Cutoff* queries = cutoff_count <= 32 ? local_cutoffs : datamunge_alloc(cutoff_count * sizeof(Cutoff));
  double* discounts = limit <= 128 ? local_discounts : datamunge_alloc((size_t)limit * sizeof(double));
  datamunge_status status = DATAMUNGE_OK;
  if (!queries || !discounts) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "recommendation_metrics: cannot allocate workspace");
    goto cleanup;
  }
  for (size_t i = 0; i < cutoff_count; ++i) queries[i] = (Cutoff){cutoffs[i], i};
  qsort(queries, cutoff_count, sizeof *queries, compare_cutoffs);
  for (int64_t r = 0; r < limit; ++r) discounts[r] = log2((double)r + 2.0);

  int64_t eligible = 0;
  const size_t metric_width = 3 * cutoff_count;
  memset(averages, 0, metric_width * sizeof *averages);
  for (int64_t u = 0; u < users; ++u) {
    const int64_t offset = u * items;
    int64_t* ids = ranked + u * max_k;
    double* metric = per_user + (size_t)u * metric_width;
    int64_t histogram[31] = {0};
    int64_t depth = 0;
    status = rank_items(scores + offset, grades + offset, seen + offset, items, limit, ids, &depth, histogram);
    if (status != DATAMUNGE_OK) goto cleanup;
    for (int64_t i = depth; i < max_k; ++i) ids[i] = -1;
    int highest = 30;
    while (highest && histogram[highest] == 0) --highest;
    if (highest == 0) {
      for (size_t i = 0; i < metric_width; ++i) metric[i] = NAN;
      continue;
    }
    ++eligible;
    score_ranking(grades + offset, ids, depth, histogram, highest, discounts, queries, cutoff_count, metric, averages);
  }
  if (eligible == 0) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "recommendation_metrics: no eligible user has a positive grade");
    goto cleanup;
  }
  for (size_t i = 0; i < metric_width; ++i) averages[i] /= (double)eligible;
  *eligible_users = eligible;
cleanup:
  if (queries != local_cutoffs) datamunge_free(queries);
  if (discounts != local_discounts) datamunge_free(discounts);
  return status;
}
