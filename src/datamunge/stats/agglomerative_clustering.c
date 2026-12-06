/** @file agglomerative_clustering.c
 *  @brief Agglomerative fit, distance updates, and cuts of the native merge history.
 */
#include <datamunge/stats/agglomerative_clustering.h>

#include <datamunge/base/alloc.h>

#include "detail/density_kernels.h"

#include <float.h>

/** @brief A live cluster in a reusable distance-matrix row. */
typedef struct ClusterSlot {
  size_t id;           /**< Public cluster ID. */
  size_t size;         /**< Member count, or zero when the slot is vacant. */
  size_t nearest;      /**< Slot of the nearest cluster with a greater ID, or SIZE_MAX. */
  double distance;     /**< Distance to nearest, or DBL_MAX when no pair is eligible. */
} ClusterSlot;

/** @brief Reports a failed workspace allocation. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "AgglomerativeClustering: out of memory");
}

/** @brief Evaluates the stated metric, keeping Ward distances squared during fitting. */
static double point_distance(datamunge_cmat_f64 points, size_t i, size_t j,
    datamunge_stats_AgglomerativeClusteringOptions options) {
  if (options.metric == DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN) {
    const double squared = density_squared_euclidean(points, i, j);
    return options.linkage == DATAMUNGE_STATS_LINKAGE_WARD ? squared : sqrt(squared);
  }
  double sum = 0;
  for (size_t c = 0; c < points.cols; ++c)
    sum += fabs(datamunge_cmat_f64_get(points, i, c) - datamunge_cmat_f64_get(points, j, c));
  return sum;
}

/** @brief Lance–Williams update, preserving the operand order of the fitted linkage. */
static double merged_distance(datamunge_stats_LinkageCriterion linkage, size_t na, size_t nb, size_t nc,
    double ac, double bc, double ab) {
  switch (linkage) {
    case DATAMUNGE_STATS_LINKAGE_SINGLE: return bc < ac ? bc : ac;
    case DATAMUNGE_STATS_LINKAGE_COMPLETE: return ac < bc ? bc : ac;
    case DATAMUNGE_STATS_LINKAGE_AVERAGE:
      return ((double)na * ac + (double)nb * bc) / (double)(na + nb);
    case DATAMUNGE_STATS_LINKAGE_WARD:
      return ((double)(na + nc) * ac + (double)(nb + nc) * bc - (double)nc * ab) / (double)(na + nb + nc);
    default: return 0;
  }
}

/** @brief Refreshes one cached row minimum when the previous neighbour has merged. */
static void refresh_nearest(ClusterSlot* slots, size_t n, size_t row, const double* distances) {
  const size_t id = slots[row].id;
  size_t nearest = SIZE_MAX;
  double best = DBL_MAX;
  for (size_t j = 0; j < n; ++j) {
    if (!slots[j].size || slots[j].id <= id) continue;
    const double distance = distances[j];
    if (distance < best || (nearest != SIZE_MAX && distance == best && slots[j].id < slots[nearest].id)) {
      nearest = j;
      best = distance;
    }
  }
  slots[row].nearest = nearest;
  slots[row].distance = best;
}

/** @brief Chooses the least eligible row minimum, breaking equal-distance ties by first cluster ID. */
static size_t choose_row(const ClusterSlot* slots, size_t n) {
  size_t best = SIZE_MAX;
  for (size_t i = 0; i < n; ++i) {
    if (!slots[i].size || slots[i].nearest == SIZE_MAX) continue;
    if (best == SIZE_MAX || slots[i].distance < slots[best].distance ||
        (slots[i].distance == slots[best].distance && slots[i].id < slots[best].id))
      best = i;
  }
  return best;
}

const char* datamunge_stats_LinkageCriterion_name(datamunge_stats_LinkageCriterion linkage) {
  switch (linkage) {
    case DATAMUNGE_STATS_LINKAGE_SINGLE: return "single";
    case DATAMUNGE_STATS_LINKAGE_COMPLETE: return "complete";
    case DATAMUNGE_STATS_LINKAGE_AVERAGE: return "average";
    case DATAMUNGE_STATS_LINKAGE_WARD: return "ward";
    default: return "unknown";
  }
}

datamunge_status datamunge_stats_AgglomerativeClusteringOptions_validate(
    datamunge_stats_AgglomerativeClusteringOptions options) {
  if (options.linkage == DATAMUNGE_STATS_LINKAGE_WARD && options.metric != DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AgglomerativeClustering: ward linkage requires Euclidean distance");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_AgglomerativeClustering_cut(
    const datamunge_stats_AgglomerativeClustering_Merge* merges, size_t merge_count, size_t n,
    size_t n_clusters, datamunge_vec_sz labels) {
  if (!n_clusters || n_clusters > n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AgglomerativeClustering::cut: n_clusters out of range");
  const size_t used = n - n_clusters;
  if (labels.size < n || !labels.data || used > merge_count || (used && !merges))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AgglomerativeClustering::cut: incomplete history or output");
  if (used > SIZE_MAX - n)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "AgglomerativeClustering::cut: too many nodes");
  if (!used) {
    for (size_t i = 0; i < n; ++i) *datamunge_vec_sz_at(labels, i) = i;
    return DATAMUNGE_OK;
  }
  const size_t nodes = n + used;
  size_t* scratch = datamunge_calloc(nodes, 2 * sizeof(*scratch));
  if (!scratch) return no_memory();
  size_t* parents = scratch;
  size_t* ranks = scratch + nodes;
  for (size_t i = 0; i < nodes; ++i) parents[i] = i;
  for (size_t j = 0; j < used; ++j) {
    const size_t node = n + j, a = merges[j].cluster_a, b = merges[j].cluster_b;
    if (a >= node || b >= node || a == b || parents[a] != a || parents[b] != b) {
      datamunge_free(scratch);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AgglomerativeClustering::cut: invalid merge history");
    }
    parents[a] = parents[b] = node;
  }
  /* Parent IDs always increase, so each parent already points to its final root. */
  for (size_t i = nodes; i-- > 0;) parents[i] = parents[parents[i]];
  size_t next = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t root = parents[i];
    if (!ranks[root]) ranks[root] = ++next;
    *datamunge_vec_sz_at(labels, i) = ranks[root] - 1;
  }
  datamunge_free(scratch);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fit_agglomerative_clustering(datamunge_cmat_f64 points,
    datamunge_stats_AgglomerativeClusteringOptions options, datamunge_stats_AgglomerativeClustering_Merge* merges,
    size_t merge_count, datamunge_vec_sz labels) {
  if (!points.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AgglomerativeClustering: feature_columns must not be empty");
  DATAMUNGE_TRY(datamunge_stats_AgglomerativeClusteringOptions_validate(options));
  const size_t n = points.rows;
  if (!options.n_clusters || options.n_clusters > n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AgglomerativeClustering: n_clusters out of range");
  if (n < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AgglomerativeClustering: need at least 2 complete observations");
  if (!points.data || !merges || merge_count < n - 1 || !labels.data || labels.size < n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AgglomerativeClustering: missing input or output buffer");
  if (n > SIZE_MAX / sizeof(double) / n || n > SIZE_MAX / sizeof(ClusterSlot))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "AgglomerativeClustering: distance workspace is too large");

  double* distances = datamunge_alloc(n * n * sizeof(*distances));
  ClusterSlot* slots = datamunge_alloc(n * sizeof(*slots));
  datamunge_status status = DATAMUNGE_OK;
  if (!distances || !slots) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    slots[i] = (ClusterSlot){i, 1, SIZE_MAX, DBL_MAX};
    double* row = distances + i * n;
    for (size_t j = i + 1; j < n; ++j) {
      const double d = point_distance(points, i, j, options);
      row[j] = distances[j * n + i] = d;
      if (d < slots[i].distance) {
        slots[i].nearest = j;
        slots[i].distance = d;
      }
    }
  }

  for (size_t step = 0; step < n - 1; ++step) {
    const size_t a = choose_row(slots, n);
    if (a == SIZE_MAX) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AgglomerativeClustering: no eligible merge distance");
      goto done;
    }
    const size_t b = slots[a].nearest, na = slots[a].size, nb = slots[b].size;
    const double ab = slots[a].distance;
    const double height = options.linkage == DATAMUNGE_STATS_LINKAGE_WARD ? sqrt(ab > 0 ? ab : 0) : ab;
    merges[step] = (datamunge_stats_AgglomerativeClustering_Merge){slots[a].id, slots[b].id, height, na + nb};

    /* Replace one retired row with the new cluster, retaining all other live distances. */
    double* row = distances + a * n;
    const double* retired = distances + b * n;
    for (size_t c = 0; c < n; ++c) {
      if (!slots[c].size || c == a || c == b) continue;
      row[c] = distances[c * n + a] = merged_distance(options.linkage, na, nb, slots[c].size, row[c], retired[c], ab);
    }
    slots[a] = (ClusterSlot){n + step, na + nb, SIZE_MAX, DBL_MAX};
    slots[b].size = 0;
    for (size_t c = 0; c < n; ++c) {
      if (!slots[c].size || c == a) continue;
      if (slots[c].nearest == a || slots[c].nearest == b) {
        refresh_nearest(slots, n, c, distances + c * n);
      } else if (row[c] < slots[c].distance) {
        /* New IDs are largest, so an equal distance retains the old neighbour. */
        slots[c].nearest = a;
        slots[c].distance = row[c];
      }
    }
  }
done:
  datamunge_free(slots);
  datamunge_free(distances);
  if (status != DATAMUNGE_OK) return status;
  return datamunge_stats_AgglomerativeClustering_cut(merges, n - 1, n, options.n_clusters, labels);
}
