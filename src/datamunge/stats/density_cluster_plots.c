/** @file density_cluster_plots.c
 *  @brief Native density diagnostics and their plot layers.
 */
#include <datamunge/stats/density_cluster_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/class_regions.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>

#include "../base/order_statistic.h"
#include "detail/density_kernels.h"

#include <inttypes.h>
#include <stdlib.h>

/** @brief The sorted-distance curve. */
static const datamunge_plot_RGB blue = {37, 99, 235, 1};
/** @brief Knee marker and selected-band outline. */
static const datamunge_plot_RGB orange = {234, 88, 12, 1};
/** @brief Noise points and unselected bands. */
static const datamunge_plot_RGB grey = {148, 163, 184, 1};
/** @brief The ring drawn around a border point. */
static const datamunge_plot_RGB ink = {17, 24, 39, 1};

/** @brief Reports an allocation failure for the diagnostic. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "density cluster diagnostics: out of memory");
}

/** @brief Sets the four plot text fields from borrowed views. */
static datamunge_status set_text(datamunge_plot_PlotBuilder* plot, const char* title, const char* subtitle,
    datamunge_text x_label, datamunge_text y_label) {
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x_label));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, y_label);
}

datamunge_status datamunge_stats_k_distances(datamunge_cmat_f64 points, size_t k, datamunge_vec_f64 out) {
  if (!k || k >= points.rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "k_distances: k must be between 1 and rows - 1");
  if ((points.cols && !points.data) || !out.data || out.size < points.rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "k_distances: missing input or output buffer");
  double* row = datamunge_calloc(points.rows - 1, sizeof(*row));
  if (!row) return no_memory();
  for (size_t i = 0; i < points.rows; ++i) {
    size_t count = 0;
    for (size_t j = 0; j < points.rows; ++j) {
      if (i == j) continue;
      const double distance = density_euclidean(points, i, j);
      if (!isnan(distance)) row[count++] = distance;
    }
    *datamunge_vec_f64_at(out, i) = k <= count ? datamunge_select_kth_f64(row, count, k - 1) : NAN;
  }
  datamunge_free(row);
  return DATAMUNGE_OK;
}

/** @brief Sorts real distances first and any NaNs last. */
static int compare_double(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  if (isnan(x)) return !isnan(y);
  if (isnan(y)) return -1;
  return (x > y) - (x < y);
}

/** @brief Finds the first point farthest below the chord of a sorted curve. */
static size_t sorted_knee(const double* distances, size_t n) {
  const double low = distances[0], high = distances[n - 1], span = high > low ? high - low : 1.0;
  const double ay = (low - low) / span, by = (high - low) / span;
  double best_distance = -1;
  size_t best = 0;
  for (size_t i = 0; i < n; ++i) {
    const double x = ((double)(i + 1) - 1.0) / ((double)n - 1.0);
    const double below = ay + (by - ay) * x - (distances[i] - low) / span;
    if (below > best_distance) {
      best = i;
      best_distance = below;
    }
  }
  return best;
}

datamunge_status datamunge_stats_plot_k_distance(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 points,
    size_t k, const double* eps) {
  const size_t n = points.rows;
  if (n < 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_k_distance: need at least 3 rows");
  if (!plot) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_k_distance: missing plot builder");
  double* scratch = datamunge_calloc(n, 2 * sizeof(double));
  if (!scratch) return no_memory();
  double* distances = scratch;
  double* ranks = scratch + n;
  datamunge_status status = datamunge_stats_k_distances(points, k, datamunge_vec_f64_of(distances, n));
  if (status != DATAMUNGE_OK) goto done;
  qsort(distances, n, sizeof(*distances), compare_double);
  for (size_t i = 0; i < n; ++i) ranks[i] = (double)(i + 1);
  const size_t knee = sorted_knee(distances, n);
  status = datamunge_plot_line(plot, ranks, n, distances, n, datamunge_text_of(""), blue, 2);
  if (status != DATAMUNGE_OK) goto done;
  status = datamunge_plot_points(plot, ranks + knee, 1, distances + knee, 1, datamunge_text_of("knee"), orange, 8);
  if (status != DATAMUNGE_OK) goto done;
  char value[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], title[100], subtitle[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE + 96], y_label[70];
  datamunge_plot_format_value(distances[knee], 4, value, sizeof(value));
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "knee at %s (rank %zu of %zu)", value, knee + 1, n);
  if (eps) {
    size_t core = 0;
    for (size_t i = 0; i < n; ++i) core += distances[i] <= *eps;
    const double x[] = {ranks[0], ranks[n - 1]}, y[] = {*eps, *eps};
    char label[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE + 96];
    datamunge_plot_format_value(*eps, 4, value, sizeof(value));
    datamunge_text_snprintf(label, sizeof(label), "eps = %s: %zu of %zu core", value, core, n);
    status = datamunge_plot_line(plot, x, 2, y, 2, datamunge_text_of(label), (datamunge_plot_RGB){100, 116, 139, 1}, 1.4);
    if (status != DATAMUNGE_OK) goto done;
  }
  datamunge_text_snprintf(title, sizeof(title), "Sorted %zu-nearest-neighbour distances", k);
  datamunge_text_snprintf(y_label, sizeof(y_label), "distance to neighbour %zu", k);
  status = set_text(plot, title, subtitle, datamunge_text_of("points, sorted"), datamunge_text_of(y_label));
done:
  datamunge_free(scratch);
  return status;
}

datamunge_status datamunge_stats_dbscan_point_types(datamunge_cmat_f64 points, double eps, size_t min_samples,
    datamunge_stats_DensityPointType* out) {
  const size_t n = points.rows;
  if (!(eps > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dbscan_point_types: eps must be positive");
  if (!min_samples) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dbscan_point_types: min_samples must be at least 1");
  if (n && (!out || (points.cols && !points.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dbscan_point_types: missing input or output buffer");
  if (!n) return DATAMUNGE_OK;
  if (min_samples > n) {
    for (size_t i = 0; i < n; ++i) out[i] = DATAMUNGE_STATS_DENSITY_NOISE;
    return DATAMUNGE_OK;
  }
  size_t* counts = datamunge_calloc(n, sizeof(*counts));
  if (!counts) return no_memory();
  for (size_t i = 0; i < n; ++i) {
    if (density_euclidean(points, i, i) <= eps) ++counts[i];
    for (size_t j = i + 1; j < n; ++j) {
      if (density_euclidean(points, i, j) <= eps) {
        ++counts[i];
        ++counts[j];
      }
    }
  }
  for (size_t i = 0; i < n; ++i)
    out[i] = counts[i] >= min_samples ? DATAMUNGE_STATS_DENSITY_CORE : DATAMUNGE_STATS_DENSITY_NOISE;
  for (size_t i = 0; i < n; ++i) {
    if (out[i] == DATAMUNGE_STATS_DENSITY_CORE) continue;
    for (size_t j = 0; j < n; ++j) {
      if (out[j] == DATAMUNGE_STATS_DENSITY_CORE && density_euclidean(points, i, j) <= eps) {
        out[i] = DATAMUNGE_STATS_DENSITY_BORDER;
        break;
      }
    }
  }
  datamunge_free(counts);
  return DATAMUNGE_OK;
}

/** @brief A labelled row ordered by cluster and then by original display order. */
typedef struct DensityRow {
  int64_t label;   /**< Cluster label, or -1 for noise. */
  size_t position; /**< Position in the original rows or in the spanning-tree walk. */
} DensityRow;

/** @brief Compares two labelled rows including their original order. */
static int compare_row(const void* a, const void* b) {
  const DensityRow* x = a;
  const DensityRow* y = b;
  if (x->label != y->label) return (x->label > y->label) - (x->label < y->label);
  return (x->position > y->position) - (x->position < y->position);
}

datamunge_status datamunge_stats_plot_dbscan_point_types(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_DensityPlotSample* sample, double eps, size_t min_samples,
    datamunge_text x_label, datamunge_text y_label) {
  if (!plot || !sample || !sample->x.size || !sample->x.data || !sample->y.data || !sample->labels
      || !sample->types || sample->x.size != sample->y.size || sample->x.size != sample->label_count
      || sample->x.size != sample->type_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "plot_dbscan_point_types: x, y, labels and types must be non-empty and the same size");
  const size_t n = sample->x.size;
  int64_t clusters = 0;
  for (size_t i = 0; i < n; ++i) {
    if (sample->types[i] == DATAMUNGE_STATS_DENSITY_NOISE && sample->labels[i] >= 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_dbscan_point_types: a noise point has a cluster label");
    if (sample->labels[i] >= clusters) clusters = (int64_t)sample->labels[i] + 1;
  }
  DensityRow* rows = datamunge_calloc(n, sizeof(*rows));
  double* scratch = datamunge_calloc(n, 4 * sizeof(*scratch));
  datamunge_status status = DATAMUNGE_OK;
  if (!rows || !scratch) {
    status = no_memory();
    goto done;
  }
  const double pi = 0x1.921fb54442d18p+1;
  for (size_t i = 0; i < n; ++i) {
    rows[i] = (DensityRow){sample->labels[i], i};
    if (sample->types[i] == DATAMUNGE_STATS_DENSITY_CORE) continue;
    double x[49], y[49];
    for (int s = 0; s <= 48; ++s) {
      const double a = 2 * pi * s / 48;
      x[s] = datamunge_cvec_f64_get(sample->x, i) + eps * cos(a);
      y[s] = datamunge_cvec_f64_get(sample->y, i) + eps * sin(a);
    }
    const datamunge_plot_RGB color = sample->types[i] == DATAMUNGE_STATS_DENSITY_NOISE ? grey
        : datamunge_plot_tint(datamunge_plot_class_color((size_t)sample->labels[i]), 0.4);
    status = datamunge_plot_line(plot, x, 49, y, 49, datamunge_text_of(""), color, 0.9);
    if (status != DATAMUNGE_OK) goto done;
  }
  qsort(rows, n, sizeof(*rows), compare_row);
  double* cx = scratch;
  double* cy = cx + n;
  double* bx = cy + n;
  double* by = bx + n;
  size_t core = 0, border = 0, noise = 0;
  for (size_t i = 0; i < n;) {
    const int64_t cluster = rows[i].label;
    size_t nc = 0, nb = 0;
    do {
      const size_t point = rows[i++].position;
      const double x = datamunge_cvec_f64_get(sample->x, point), y = datamunge_cvec_f64_get(sample->y, point);
      if (sample->types[point] == DATAMUNGE_STATS_DENSITY_CORE) {
        cx[nc] = x;
        cy[nc++] = y;
      } else {
        bx[nb] = x;
        by[nb++] = y;
      }
    } while (i < n && rows[i].label == cluster);
    if (cluster < -1) continue;
    if (cluster == -1) {
      noise = nb;
      if (nb) status = datamunge_plot_points(plot, bx, nb, by, nb, datamunge_text_of("noise"), grey, 4.5);
    } else {
      const datamunge_plot_RGB c = datamunge_plot_class_color((size_t)cluster);
      char label[48];
      if (nc) {
        datamunge_text_snprintf(label, sizeof(label), "cluster %" PRId64 " core", cluster);
        status = datamunge_plot_points(plot, cx, nc, cy, nc, datamunge_text_of(label), c, 4.5);
      }
      if (nb && status == DATAMUNGE_OK) {
        status = datamunge_plot_points(plot, bx, nb, by, nb, datamunge_text_of(""), ink, 4.5);
        if (status == DATAMUNGE_OK) {
          datamunge_text_snprintf(label, sizeof(label), "cluster %" PRId64 " border", cluster);
          status = datamunge_plot_points(plot, bx, nb, by, nb, datamunge_text_of(label), datamunge_plot_tint(c, 0.35), 3);
        }
      }
      core += nc;
      border += nb;
    }
    if (status != DATAMUNGE_OK) goto done;
  }
  char value[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], subtitle[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE + 160];
  datamunge_plot_format_value(eps, 3, value, sizeof(value));
  datamunge_text_snprintf(subtitle, sizeof(subtitle),
      "eps %s, min_samples %zu: %zu core, %zu border, %zu noise; %" PRId64 " cluster%s",
      value, min_samples, core, border, noise, clusters, clusters == 1 ? "" : "s");
  status = datamunge_plot_PlotSettings_set_aspect(datamunge_plot_settings(plot), 1);
  if (status == DATAMUNGE_OK)
    status = set_text(plot, "DBSCAN point roles", subtitle, x_label, y_label);
done:
  datamunge_free(scratch);
  datamunge_free(rows);
  return status;
}

/** @brief Returns the legacy error for a missing or disconnected spanning tree. */
static datamunge_status incomplete_tree(void) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mst_reachability: the tree must span the points");
}

datamunge_status datamunge_stats_mst_reachability(const datamunge_stats_HdbscanFit* fit, datamunge_stats_MstReachability out) {
  if (!fit || !fit->n || fit->mst_count != fit->n - 1 || (fit->mst_count && !fit->minimum_spanning_tree))
    return incomplete_tree();
  const size_t n = fit->n;
  if (out.order.size < n || out.distance.size < n || !out.order.data || !out.distance.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mst_reachability: missing output buffer");

  size_t* head = datamunge_calloc(n, sizeof(*head));
  size_t* links = datamunge_calloc(fit->mst_count, 2 * sizeof(*links));
  double* best = datamunge_calloc(n, sizeof(*best));
  unsigned char* seen = datamunge_calloc(n, sizeof(*seen));
  datamunge_status status = DATAMUNGE_OK;
  if (!head || !links || !best || !seen) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    head[i] = SIZE_MAX;
    best[i] = INFINITY;
  }
  /* Walking adjacency lists in input order preserves ties between duplicate edges. */
  for (size_t i = fit->mst_count; i-- > 0;) {
    const datamunge_stats_HdbscanMstEdge e = fit->minimum_spanning_tree[i];
    if (e.first >= n || e.second >= n) {
      status = incomplete_tree();
      goto done;
    }
    links[2 * i] = head[e.first];
    head[e.first] = 2 * i;
    links[2 * i + 1] = head[e.second];
    head[e.second] = 2 * i + 1;
  }
  size_t next = 0;
  for (size_t step = 0; step < n; ++step) {
    if (step) {
      next = n;
      for (size_t i = 0; i < n; ++i)
        if (!seen[i] && isfinite(best[i]) && (next == n || best[i] < best[next])) next = i;
      if (next == n) {
        status = incomplete_tree();
        goto done;
      }
    }
    seen[next] = 1;
    *datamunge_vec_sz_at(out.order, step) = next;
    *datamunge_vec_f64_at(out.distance, step) = best[next];
    for (size_t link = head[next]; link != SIZE_MAX; link = links[link]) {
      const datamunge_stats_HdbscanMstEdge e = fit->minimum_spanning_tree[link / 2];
      const size_t point = link % 2 ? e.first : e.second;
      if (!seen[point] && e.distance < best[point]) best[point] = e.distance;
    }
  }
done:
  datamunge_free(seen);
  datamunge_free(best);
  datamunge_free(links);
  datamunge_free(head);
  return status;
}

datamunge_status datamunge_stats_plot_mst_reachability(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_HdbscanFit* fit) {
  if (!fit || !fit->n || fit->mst_count != fit->n - 1) return incomplete_tree();
  if (!plot || !fit->labels)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_mst_reachability: missing labels or plot builder");
  const size_t n = fit->n;
  size_t* order = datamunge_calloc(n, sizeof(*order));
  double* scratch = datamunge_calloc(n, 3 * sizeof(*scratch));
  DensityRow* rows = datamunge_calloc(n, sizeof(*rows));
  datamunge_status status = DATAMUNGE_OK;
  if (!order || !scratch || !rows) {
    status = no_memory();
    goto done;
  }
  double* distance = scratch;
  double* pos = scratch + n;
  double* heights = pos + n;
  status = datamunge_stats_mst_reachability(fit, (datamunge_stats_MstReachability){
      datamunge_vec_sz_of(order, n), datamunge_vec_f64_of(distance, n)});
  if (status != DATAMUNGE_OK) goto done;

  double tallest = 0;
  int64_t largest_label = -1;
  for (size_t i = 0; i < n; ++i) {
    if (isfinite(distance[i]) && distance[i] > tallest) tallest = distance[i];
    if (fit->labels[i] > largest_label) largest_label = fit->labels[i];
    rows[i] = (DensityRow){fit->labels[order[i]], i};
  }
  const uint64_t clusters = (uint64_t)largest_label + 1;
  const double zero = 0;
  status = datamunge_plot_bars(plot, &zero, 1, &tallest, 1, datamunge_text_of("walk start"),
      (datamunge_plot_RGB){226, 232, 240, 1}, .85);
  if (status != DATAMUNGE_OK) goto done;
  qsort(rows + 1, n - 1, sizeof(*rows), compare_row);
  size_t noise = fit->labels[order[0]] < 0;
  for (size_t i = 1; i < n;) {
    const int64_t cluster = rows[i].label;
    size_t count = 0;
    do {
      const size_t j = rows[i++].position;
      pos[count] = (double)j;
      heights[count++] = distance[j];
    } while (i < n && rows[i].label == cluster);
    if (cluster < -1) continue;
    char label[48];
    if (cluster < 0) {
      noise += count;
    } else {
      datamunge_text_snprintf(label, sizeof(label), "cluster %" PRId64, cluster);
    }
    status = datamunge_plot_bars(plot, pos, count, heights, count, datamunge_text_of(cluster < 0 ? "noise" : label),
        cluster < 0 ? grey : datamunge_plot_class_color((size_t)cluster), .85);
    if (status != DATAMUNGE_OK) goto done;
  }
  status = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot), 0, 1.35 * tallest);
  if (status != DATAMUNGE_OK) goto done;
  char value[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], subtitle[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE + 96];
  datamunge_plot_format_value(tallest, 4, value, sizeof(value));
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "%" PRIu64 " cluster%s, %zu noise; tallest bar %s",
      clusters, clusters == 1 ? "" : "s", noise, value);
  status = set_text(plot, "Reachability along the spanning tree", subtitle,
      datamunge_text_of("points in spanning-tree walk order"), datamunge_text_of("mutual-reachability distance"));
done:
  datamunge_free(rows);
  datamunge_free(scratch);
  datamunge_free(order);
  return status;
}

/** @brief A cluster ID and the row carrying its metadata. */
typedef struct ClusterIndex {
  size_t id;    /**< Identifier in the fit, which need not be contiguous. */
  size_t index; /**< Position in fit->clusters. */
} ClusterIndex;

/** @brief Orders cluster metadata by identifier and then by input position. */
static int compare_cluster(const void* a, const void* b) {
  const ClusterIndex* x = a;
  const ClusterIndex* y = b;
  if (x->id != y->id) return (x->id > y->id) - (x->id < y->id);
  return (x->index > y->index) - (x->index < y->index);
}

/** @brief Wraps a cluster's drawing extent and outgoing-edge list. */
typedef struct ClusterBand {
  size_t head;   /**< Index of the first outgoing edge, or SIZE_MAX. */
  double width;  /**< Space reserved for the cluster and its children. */
  double centre; /**< Horizontal centre of the cluster. */
  int visited;   /**< 1 during width calculation, 2 afterwards. */
} ClusterBand;

/** @brief A linked edge in the list of a cluster's outgoing splits. */
typedef struct CondensedLink {
  size_t next;  /**< Next outgoing edge index, or SIZE_MAX. */
  size_t child; /**< Band index for a child cluster, or SIZE_MAX. */
} CondensedLink;

/** @brief Borrowed HDBSCAN fit and scratch arrays for one band layout. */
typedef struct CondensedBands {
  const datamunge_stats_HdbscanFit* fit; /**< The original hierarchical result. */
  ClusterBand* bands;                  /**< Computed band positions by cluster row. */
  CondensedLink* links;                /**< List links by outgoing-edge row. */
} CondensedBands;

/** @brief Finds the last array row carrying the given identifier. */
static size_t cluster_row(const ClusterIndex* index, size_t count, size_t id) {
  size_t lo = 0, hi = count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (index[mid].id <= id)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo && index[lo - 1].id == id ? index[lo - 1].index : SIZE_MAX;
}

/** @brief Computes horizontal space required by a cluster and its children. */
static datamunge_status band_width(CondensedBands* tree, size_t i) {
  ClusterBand* band = &tree->bands[i];
  if (band->visited == 2) return DATAMUNGE_OK;
  if (band->visited == 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_condensed_tree: cyclic hierarchy");
  band->visited = 1;
  double children = 0;
  for (size_t e = band->head; e != SIZE_MAX; e = tree->links[e].next) {
    if (tree->fit->condensed_tree[e].child < tree->fit->n) continue;
    const size_t j = tree->links[e].child;
    if (j == SIZE_MAX) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "map::at");
    DATAMUNGE_TRY(band_width(tree, j));
    children += tree->bands[j].width;
  }
  const double birth = (double)tree->fit->clusters[i].birth_size;
  band->width = birth < children ? children : birth;
  band->visited = 2;
  return DATAMUNGE_OK;
}

/** @brief Places the children of a cluster in their original left-to-right order. */
static void place_band(CondensedBands* tree, size_t i, double left) {
  ClusterBand* band = &tree->bands[i];
  band->centre = left + 0.5 * band->width;
  double children = 0;
  for (size_t e = band->head; e != SIZE_MAX; e = tree->links[e].next) {
    const size_t j = tree->links[e].child;
    if (j != SIZE_MAX) children += tree->bands[j].width;
  }
  double x = left + 0.5 * (band->width - children);
  for (size_t e = band->head; e != SIZE_MAX; e = tree->links[e].next) {
    const size_t j = tree->links[e].child;
    if (j != SIZE_MAX) {
      place_band(tree, j, x);
      x += tree->bands[j].width;
    }
  }
}

/** @brief Converts infinite densities to the finite height for plotting. */
static double cap_lambda(long double lambda, double top) {
  const double value = (double)lambda;
  return isfinite(value) ? value : 1.05 * top;
}

/** @brief A single departure from a condensed cluster. */
typedef struct DensityEvent {
  double lambda; /**< Density at which members leave. */
  double drop;   /**< Number leaving. */
} DensityEvent;

/** @brief Sorts departures by density, with smaller membership changes first on ties. */
static int compare_event(const void* a, const void* b) {
  const DensityEvent* x = a;
  const DensityEvent* y = b;
  if (x->lambda != y->lambda) return (x->lambda > y->lambda) - (x->lambda < y->lambda);
  return (x->drop > y->drop) - (x->drop < y->drop);
}

/** @brief Emits one row of a polygon and its reflected point on the other side of the band. */
static void band_point(double* x, double* y, size_t i, size_t last, double centre, double width, double height) {
  x[i] = centre - width / 2;
  x[last - i] = centre + width / 2;
  y[i] = y[last - i] = -height;
}

/** @brief Draws the density steps, optional outline, and join lines of a single band. */
static datamunge_status draw_band(datamunge_plot_PlotBuilder* plot, const CondensedBands* tree, size_t row,
    size_t band_row, double top, double* x, double* y, DensityEvent* events, size_t selected, char* stability) {
  static const datamunge_plot_RGB line = {51, 65, 85, 1}; /**< Labels and joins between bands. */
  const datamunge_stats_HdbscanCluster* cluster = &tree->fit->clusters[row];
  const ClusterBand band = tree->bands[band_row];
  size_t count = 0;
  for (size_t e = band.head; e != SIZE_MAX; e = tree->links[e].next) {
    const datamunge_stats_HdbscanCondensedEdge edge = tree->fit->condensed_tree[e];
    events[count++] = (DensityEvent){cap_lambda(edge.lambda, top), (double)edge.child_size};
  }
  qsort(events, count, sizeof(*events), compare_event);
  const size_t points = 2 * (2 * count + 1);
  double remaining = (double)cluster->birth_size;
  const double birth = cap_lambda(cluster->birth_lambda, top);
  band_point(x, y, 0, points - 1, band.centre, remaining, birth);
  for (size_t i = 0; i < count; ++i) {
    band_point(x, y, 2 * i + 1, points - 1, band.centre, remaining, events[i].lambda);
    remaining -= events[i].drop;
    if (remaining < 0) remaining = 0.0;
    band_point(x, y, 2 * i + 2, points - 1, band.centre, remaining, events[i].lambda);
  }
  const datamunge_plot_RGB color = cluster->selected ? datamunge_plot_tint(datamunge_plot_class_color(selected), .35) : grey;
  DATAMUNGE_TRY(datamunge_plot_polygon(plot, x, points, y, points, color, true));
  if (cluster->selected) {
    DATAMUNGE_TRY(datamunge_plot_polygon(plot, x, points, y, points, orange, false));
    datamunge_plot_format_value((double)cluster->stability, 3, stability, DATAMUNGE_PLOT_FORMAT_VALUE_SIZE);
    DATAMUNGE_TRY(datamunge_plot_text(plot, band.centre, -birth - .06 * top, datamunge_text_of(stability), line, 12, .5));
  }
  for (size_t e = band.head; e != SIZE_MAX; e = tree->links[e].next) {
    const datamunge_stats_HdbscanCondensedEdge edge = tree->fit->condensed_tree[e];
    if (edge.child < tree->fit->n) continue;
    const size_t child = tree->links[e].child;
    const double height = -cap_lambda(edge.lambda, top);
    const double lx[] = {band.centre, child != SIZE_MAX ? tree->bands[child].centre : 0};
    const double ly[] = {height, height};
    DATAMUNGE_TRY(datamunge_plot_line(plot, lx, 2, ly, 2, datamunge_text_of(""), line, 1.2));
  }
  return DATAMUNGE_OK;
}

/** @brief Sets density tick marks and the hidden horizontal grid of the condensed tree. */
static datamunge_status condensed_ticks(datamunge_plot_PlotBuilder* plot, double width, double top) {
  const double raw = top / 4, mag = pow(10, floor(log10(raw)));
  const double step = raw / mag <= 1 ? mag : raw / mag <= 2 ? 2 * mag : raw / mag <= 5 ? 5 * mag : 10 * mag;
  const double limit = 1.05 * top + 1e-12;
  const double estimate = step > 0 ? ceil(limit / step) + 2 : 1;
  char inline_text[8][DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  if (!(estimate < (double)(SIZE_MAX / sizeof(*inline_text)))) return no_memory();
  const size_t capacity = (size_t)estimate;
  double inline_positions[8];
  datamunge_text inline_labels[8];
  const bool large = capacity > 8;
  double* positions = large ? datamunge_calloc(capacity, sizeof(*positions)) : inline_positions;
  datamunge_text* labels = large ? datamunge_calloc(capacity, sizeof(*labels)) : inline_labels;
  char (*text)[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE] =
      large ? datamunge_calloc(capacity, sizeof(*text)) : inline_text;
  datamunge_status status;
  if (!positions || !labels || !text) {
    status = no_memory();
    goto done;
  }
  size_t n = 0;
  for (double value = 0; value <= limit; value += step) {
    if (n == capacity) {
      status = no_memory();
      goto done;
    }
    positions[n] = -value;
    datamunge_plot_format_value(value, 4, text[n], sizeof(text[n]));
    labels[n] = datamunge_text_of(text[n]);
    ++n;
    if (!(step > 0)) break;
  }
  status = datamunge_plot_y_ticks(plot, positions, n, labels, n);
done:
  if (large) {
    datamunge_free(text);
    datamunge_free(labels);
    datamunge_free(positions);
  }
  if (status != DATAMUNGE_OK) return status;
  const double origin = 0;
  const datamunge_text blank = datamunge_text_of("");
  DATAMUNGE_TRY(datamunge_plot_x_ticks(plot, &origin, 1, &blank, 1));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  settings->show_grid = false;
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, -.02 * width, 1.02 * width));
  return datamunge_plot_PlotSettings_set_y_limits(settings, -1.08 * top, .06 * top);
}

datamunge_status datamunge_stats_plot_condensed_tree(datamunge_plot_PlotBuilder* plot, const datamunge_stats_HdbscanFit* fit) {
  if (!fit || !fit->cluster_count || !fit->clusters)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_condensed_tree: the fit has no clusters");
  if (!plot || (fit->condensed_count && !fit->condensed_tree))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_condensed_tree: missing tree or plot builder");

  const size_t n = fit->cluster_count, m = fit->condensed_count;
  ClusterIndex* index = datamunge_calloc(n, sizeof(*index));
  ClusterBand* bands = datamunge_calloc(n, sizeof(*bands));
  CondensedLink* links = datamunge_calloc(m, sizeof(*links));
  DensityEvent* events = datamunge_calloc(m, sizeof(*events));
  double* x = m < SIZE_MAX / 4 ? datamunge_calloc(4 * m + 2, sizeof(double)) : NULL;
  double* y = m < SIZE_MAX / 4 ? datamunge_calloc(4 * m + 2, sizeof(double)) : NULL;
  datamunge_text_buffer marks = {0}, subtitle = {0};
  datamunge_status status = DATAMUNGE_OK;
  if (!index || !bands || !links || !events || !x || !y) {
    status = no_memory();
    goto done;
  }
  long double max_density = 0;
  for (size_t i = 0; i < n; ++i) {
    index[i] = (ClusterIndex){fit->clusters[i].id, i};
    bands[i].head = SIZE_MAX;
    const long double birth = fit->clusters[i].birth_lambda;
    if (isfinite((double)birth) && birth > max_density) max_density = birth;
  }
  qsort(index, n, sizeof(*index), compare_cluster);
  for (size_t e = m; e-- > 0;) {
    const datamunge_stats_HdbscanCondensedEdge edge = fit->condensed_tree[e];
    if (isfinite((double)edge.lambda) && edge.lambda > max_density) max_density = edge.lambda;
    const size_t parent = cluster_row(index, n, edge.parent);
    if (parent == SIZE_MAX) continue;
    links[e].next = bands[parent].head;
    links[e].child = edge.child < fit->n ? SIZE_MAX : cluster_row(index, n, edge.child);
    bands[parent].head = e;
  }
  const double top = max_density > 0 ? (double)max_density : 1;
  const size_t root = cluster_row(index, n, fit->clusters[0].id);
  CondensedBands tree = {fit, bands, links};
  status = band_width(&tree, root);
  if (status != DATAMUNGE_OK) goto done;
  place_band(&tree, root, 0);

  size_t selected = 0;
  for (size_t i = 0; i < n; ++i) {
    char stability[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
    status = draw_band(plot, &tree, i, cluster_row(index, n, fit->clusters[i].id), top, x, y,
        events, selected, stability);
    if (status != DATAMUNGE_OK) goto done;
    if (fit->clusters[i].selected) {
      datamunge_text_appendf(&marks, "%s%s", selected ? ", " : "; stability ", stability);
      if (marks.failed) {
        status = no_memory();
        goto done;
      }
      ++selected;
    }
  }
  status = condensed_ticks(plot, bands[root].width, top);
  if (status != DATAMUNGE_OK) goto done;
  datamunge_text_appendf(&subtitle, "%zu of %zu condensed clusters selected%s", selected, n, marks.data ? marks.data : "");
  if (subtitle.failed) {
    status = no_memory();
    goto done;
  }
  status = set_text(plot, "Condensed tree", subtitle.data, datamunge_text_of("points (band width)"),
      datamunge_text_of("density λ = 1 / distance"));
done:
  datamunge_text_buffer_free(&subtitle);
  datamunge_text_buffer_free(&marks);
  datamunge_free(y);
  datamunge_free(x);
  datamunge_free(events);
  datamunge_free(links);
  datamunge_free(bands);
  datamunge_free(index);
  return status;
}
