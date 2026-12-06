/** @file clustering_diagnostics.c
 *  @brief Contingency summaries and traversal geometry for fitted clusterings.
 */
#include <datamunge/stats/clustering_diagnostics.h>

#include <datamunge/algorithms/fnv_hash.h>
#include <datamunge/base/alloc.h>

#include "../base/u64map.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief Reports a failed clustering diagnostics allocation. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "clustering diagnostics: out of memory");
}

/** @brief A distinct reference class and its marginal count. */
typedef struct ClassCount {
  datamunge_text name; /**< Name borrowed from the input. */
  size_t count;        /**< Count across all clusters. */
} ClassCount;

/** @brief A nonempty cell of the contingency table. */
typedef struct Cell {
  const ClassCount* truth; /**< Its interned reference class. */
  size_t count;            /**< Observations with the same cluster and class. */
  int cluster;             /**< Fitted cluster ID, or -1. */
} Cell;

/** @brief Owns the distinct contingency rows and class totals. */
typedef struct Contingency {
  Cell* cells;         /**< Nonempty cells, ordered by cluster and class name. */
  ClassCount* classes; /**< Reference-class totals; also the storage for the cells' names. */
  size_t cell_count;   /**< Number of used cells. */
  size_t class_count;  /**< Number of distinct classes. */
} Contingency;

/** @brief Orders names lexicographically as byte strings, including embedded zeros. */
static int compare_text(datamunge_text a, datamunge_text b) {
  const size_t common = a.size < b.size ? a.size : b.size;
  const int prefix = common ? memcmp(a.data, b.data, common) : 0;
  return prefix ? prefix : (a.size > b.size) - (a.size < b.size);
}

/** @brief Orders nonempty cells by cluster and then class name. */
static int compare_cells(const void* a, const void* b) {
  const Cell* x = a;
  const Cell* y = b;
  if (x->cluster != y->cluster) return (x->cluster > y->cluster) - (x->cluster < y->cluster);
  return compare_text(x->truth->name, y->truth->name);
}

/** @brief Orders the class marginals by name. */
static int compare_classes(const void* a, const void* b) {
  const ClassCount* x = a;
  const ClassCount* y = b;
  return compare_text(x->name, y->name);
}

/** @brief Releases temporary contingency storage. */
static void contingency_clear(Contingency* table) {
  datamunge_free(table->cells);
  datamunge_free(table->classes);
}

/** @brief Finds or interns a reference class, comparing bytes to resolve hash collisions. */
static datamunge_status class_index(Contingency* table, datamunge_u64map* index, datamunge_text name, size_t* out) {
  uint64_t hash = datamunge_algorithms_fnv1a_64(name);
  while (datamunge_u64map_find(index, hash, out)) {
    if (compare_text(table->classes[*out].name, name) == 0) return DATAMUNGE_OK;
    ++hash;
  }
  int inserted;
  DATAMUNGE_TRY(datamunge_u64map_emplace(index, hash, table->class_count, out, &inserted));
  table->classes[table->class_count++] = (ClassCount){name, 0};
  return DATAMUNGE_OK;
}

/** @brief Finds or creates the sparse cell for a cluster and interned class. */
static datamunge_status cell_index(Contingency* table, datamunge_u64map* index, int cluster, size_t class_id,
    size_t* out) {
  const ClassCount* truth = table->classes + class_id;
  uint64_t key = ((uint64_t)(unsigned int)cluster << 32) ^ (uint64_t)class_id;
  while (datamunge_u64map_find(index, key, out)) {
    if (table->cells[*out].cluster == cluster && table->cells[*out].truth == truth) return DATAMUNGE_OK;
    ++key;
  }
  int inserted;
  DATAMUNGE_TRY(datamunge_u64map_emplace(index, key, table->cell_count, out, &inserted));
  table->cells[table->cell_count++] = (Cell){truth, 0, cluster};
  return DATAMUNGE_OK;
}

/** @brief Tabulates aligned input and sorts its nonempty cells. */
static datamunge_status contingency(const int* labels, size_t n, const datamunge_text* truth, size_t truth_count,
    Contingency* out) {
  if (!n || n != truth_count || !labels || !truth)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "clustering diagnostics: nonempty aligned labels/classes required");
  Contingency table = {0};
  if (n > SIZE_MAX / sizeof(*table.classes) || n > SIZE_MAX / sizeof(*table.cells)) return no_memory();
  table.cells = datamunge_alloc(n * sizeof(*table.cells));
  table.classes = datamunge_alloc(n * sizeof(*table.classes));
  datamunge_u64map names = {0}, groups = {0};
  datamunge_status status = DATAMUNGE_OK;
  if (!table.cells || !table.classes) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    if (labels[i] < -1) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "clustering diagnostics: label below -1");
      goto done;
    }
    if (truth[i].size && !truth[i].data) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "clustering diagnostics: missing class name bytes");
      goto done;
    }
    size_t name, cell;
    status = class_index(&table, &names, truth[i], &name);
    if (status != DATAMUNGE_OK) goto done;
    status = cell_index(&table, &groups, labels[i], name, &cell);
    if (status != DATAMUNGE_OK) goto done;
    ++table.classes[name].count;
    ++table.cells[cell].count;
  }
  qsort(table.cells, table.cell_count, sizeof(*table.cells), compare_cells);
  *out = table;
done:
  datamunge_u64map_free(&groups);
  datamunge_u64map_free(&names);
  if (status != DATAMUNGE_OK) contingency_clear(&table);
  return status;
}

/** @brief Counts distinct unordered pairs in extended precision. */
static long double pairs(size_t n) {
  return n < 2 ? 0 : (long double)n * (n - 1) / 2;
}

/** @brief Consumes one cluster in class-name order, optionally summing the cell pairs. */
static datamunge_stats_ClusterCompositionRow summarize_cluster(const Contingency* table, size_t* cursor,
    long double* cell_pairs) {
  size_t i = *cursor;
  datamunge_stats_ClusterCompositionRow result = {0};
  result.cluster = table->cells[i].cluster;
  do {
    const Cell cell = table->cells[i++];
    result.size += cell.count;
    if (cell_pairs) *cell_pairs += pairs(cell.count);
    if (cell.count > result.majority_count) {
      result.majority_class = cell.truth->name;
      result.majority_count = cell.count;
    }
  } while (i < table->cell_count && table->cells[i].cluster == result.cluster);
  result.purity = (double)result.majority_count / result.size;
  *cursor = i;
  return result;
}

datamunge_status datamunge_stats_cluster_agreement(const int* labels, size_t n, const datamunge_text* truth,
    size_t truth_count, datamunge_stats_ClusterAgreement* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cluster_agreement: missing output");
  Contingency table = {0};
  DATAMUNGE_TRY(contingency(labels, n, truth, truth_count, &table));
  long double cells = 0, rows = 0, cols = 0;
  size_t noise = 0, correct = 0, clusters = 0;
  for (size_t i = 0; i < table.cell_count;) {
    const datamunge_stats_ClusterCompositionRow row = summarize_cluster(&table, &i, &cells);
    rows += pairs(row.size);
    if (row.cluster == -1) {
      noise = row.size;
    } else {
      ++clusters;
      correct += row.majority_count;
    }
  }
  /* Keep the original lexical summation order once the cells no longer need their class pointers. */
  qsort(table.classes, table.class_count, sizeof(*table.classes), compare_classes);
  for (size_t i = 0; i < table.class_count; ++i) cols += pairs(table.classes[i].count);
  contingency_clear(&table);
  const size_t assigned = n - noise;
  long double ari = 1;
  if (n >= 2) {
    const long double expected = rows * cols / pairs(n), denominator = (rows + cols) / 2 - expected;
    ari = denominator == 0 ? 1 : (cells - expected) / denominator;
  }
  *out = (datamunge_stats_ClusterAgreement){n, clusters, noise, (double)assigned / n,
      assigned ? (double)correct / assigned : copysign(NAN, 1.0), (double)ari};
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_cluster_composition(const int* labels, size_t n, const datamunge_text* truth,
    size_t truth_count, datamunge_stats_ClusterCompositionRow** out, size_t* row_count) {
  if (!out || !row_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cluster_composition: missing output");
  Contingency table = {0};
  DATAMUNGE_TRY(contingency(labels, n, truth, truth_count, &table));
  size_t count = 1;
  for (size_t i = 1; i < table.cell_count; ++i) count += table.cells[i].cluster != table.cells[i - 1].cluster;
  datamunge_stats_ClusterCompositionRow* rows = datamunge_calloc(count, sizeof(*rows));
  if (!rows) {
    contingency_clear(&table);
    return no_memory();
  }
  for (size_t i = 0, j = 0; i < table.cell_count; ++j) rows[j] = summarize_cluster(&table, &i, NULL);
  contingency_clear(&table);
  *out = rows;
  *row_count = count;
  return DATAMUNGE_OK;
}

/** @brief Legacy eight-colour sequence used by the cluster projection. */
static const datamunge_plot_RGB projection_palette[] = {
    {37, 99, 235, 1}, {220, 38, 38, 1}, {22, 163, 74, 1}, {147, 51, 234, 1},
    {234, 88, 12, 1}, {8, 145, 178, 1}, {190, 24, 93, 1}, {87, 83, 78, 1}};

/** @brief A projected row and its assignment. */
typedef struct ProjectionRow {
  size_t point; /**< Row in the input coordinates. */
  int label;    /**< Fitted label for the row. */
} ProjectionRow;

/** @brief Sorts points by label, preserving input order inside a label. */
static int compare_projection_row(const void* a, const void* b) {
  const ProjectionRow* x = a;
  const ProjectionRow* y = b;
  if (x->label != y->label) return (x->label > y->label) - (x->label < y->label);
  return (x->point > y->point) - (x->point < y->point);
}

/** @brief Finds the minimum and maximum of both projected coordinates. */
typedef struct ProjectionBounds {
  double xmin; /**< Least horizontal coordinate. */
  double xmax; /**< Greatest horizontal coordinate. */
  double ymin; /**< Least vertical coordinate. */
  double ymax; /**< Greatest vertical coordinate. */
} ProjectionBounds;

/** @brief Validates each observation in row order and computes the padded range. */
static datamunge_status projection_bounds(const datamunge_stats_ClusterProjection* p, ProjectionBounds* out) {
  double xmin = INFINITY, xmax = -INFINITY, ymin = INFINITY, ymax = -INFINITY;
  for (size_t i = 0; i < p->label_count; ++i) {
    if (p->labels[i] < -1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_clusters: label below -1");
    if ((p->x_valid.size && !datamunge_cvec_u8_get(p->x_valid, i)) ||
        (p->y_valid.size && !datamunge_cvec_u8_get(p->y_valid, i)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_clusters: null coordinate");
    const double x = datamunge_cvec_f64_get(p->x, i), y = datamunge_cvec_f64_get(p->y, i);
    if (!isfinite(x) || !isfinite(y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_clusters: nonfinite coordinate");
    if (x < xmin) xmin = x;
    if (xmax < x) xmax = x;
    if (y < ymin) ymin = y;
    if (ymax < y) ymax = y;
  }
  const double dx = xmax > xmin ? xmax - xmin : .2 * fmax(1., fabs(xmin));
  const double dy = ymax > ymin ? ymax - ymin : .2 * fmax(1., fabs(ymin));
  const ProjectionBounds padded = {xmin - .08 * dx, xmax + .08 * dx, ymin - .1 * dy, ymax + .35 * dy};
  if (!isfinite(padded.xmin) || !isfinite(padded.xmax) || !isfinite(padded.ymin) || !isfinite(padded.ymax))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_clusters: unrepresentable padded coordinate range");
  *out = padded;
  return DATAMUNGE_OK;
}

/** @brief Sets a plot's title and axes from borrowed text. */
static datamunge_status set_labels(datamunge_plot_PlotBuilder* plot, datamunge_text title,
    datamunge_text x, datamunge_text y) {
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, title));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, y);
}

datamunge_status datamunge_stats_plot_cluster_projection(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_ClusterProjection* p, datamunge_text title, datamunge_text x_label, datamunge_text y_label) {
  if (!plot || !p || !p->label_count || p->label_count != p->x.size || p->label_count != p->y.size ||
      !p->labels || !p->x.data || !p->y.data ||
      (p->x_valid.size && (p->x_valid.size != p->x.size || !p->x_valid.data)) ||
      (p->y_valid.size && (p->y_valid.size != p->y.size || !p->y_valid.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_clusters: nonempty aligned rows/labels required");
  ProjectionBounds bounds = {0};
  DATAMUNGE_TRY(projection_bounds(p, &bounds));

  const size_t n = p->label_count;
  ProjectionRow* rows = datamunge_calloc(n, sizeof(*rows));
  double* groups = datamunge_calloc(n, 2 * sizeof(*groups));
  datamunge_status status = DATAMUNGE_OK;
  if (!rows || !groups) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) rows[i] = (ProjectionRow){i, p->labels[i]};
  qsort(rows, n, sizeof(*rows), compare_projection_row);
  double* x = groups;
  double* y = groups + n;
  size_t color_index = 0;
  for (size_t i = 0; i < n;) {
    const int label = rows[i].label;
    size_t j = 0;
    do {
      const size_t row = rows[i++].point;
      x[j] = datamunge_cvec_f64_get(p->x, row);
      y[j++] = datamunge_cvec_f64_get(p->y, row);
    } while (i < n && rows[i].label == label);
    char name[48];
    if (label != -1) datamunge_text_snprintf(name, sizeof(name), "cluster %d", label);
    const size_t colors = sizeof(projection_palette) / sizeof(*projection_palette);
    const datamunge_plot_RGB color = label == -1 ? (datamunge_plot_RGB){107, 114, 128, 1}
        : projection_palette[color_index++ % colors];
    status = datamunge_plot_points(plot, x, j, y, j, datamunge_text_of(label == -1 ? "noise" : name), color, 4);
    if (status != DATAMUNGE_OK) goto done;
  }
  status = set_labels(plot, title, x_label, y_label);
  if (status != DATAMUNGE_OK) goto done;
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  status = datamunge_plot_PlotSettings_set_x_limits(settings, bounds.xmin, bounds.xmax);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_PlotSettings_set_y_limits(settings, bounds.ymin, bounds.ymax);
done:
  datamunge_free(groups);
  datamunge_free(rows);
  return status;
}

/** @brief Returns the error for malformed dendrogram coordinates or node references. */
static datamunge_status invalid_tree(void) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_dendrogram: invalid tree geometry");
}

datamunge_status datamunge_stats_plot_dendrogram(datamunge_plot_PlotBuilder* plot, size_t n,
    const datamunge_stats_AgglomerativeClustering_Merge* merges, size_t count, datamunge_text title) {
  if (n < 2 || count != n - 1 || !merges || !plot)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_dendrogram: incomplete fitted tree");
  if (count > SIZE_MAX - n) return invalid_tree();
  const size_t node_count = n + count;
  size_t* stack = datamunge_calloc(n, sizeof(*stack));
  unsigned char* child = datamunge_calloc(node_count, sizeof(*child));
  double* coordinates = datamunge_calloc(node_count, 2 * sizeof(*coordinates));
  datamunge_status status = DATAMUNGE_OK;
  if (!stack || !child || !coordinates) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < count; ++i) {
    const datamunge_stats_AgglomerativeClustering_Merge m = merges[i];
    if (m.cluster_a >= n + i || m.cluster_b >= n + i || m.cluster_a == m.cluster_b ||
        !isfinite(m.distance) || m.distance < 0 || m.distance > DBL_MAX / 1.12 ||
        child[m.cluster_a] || child[m.cluster_b]) {
      status = invalid_tree();
      goto done;
    }
    child[m.cluster_a] = child[m.cluster_b] = 1;
  }
  double* x = coordinates;
  double* y = coordinates + node_count;
  size_t used = 1, cursor = 0;
  stack[0] = node_count - 1;
  while (used) {
    const size_t node = stack[--used];
    if (node < n) {
      x[node] = (double)cursor++;
    } else {
      const datamunge_stats_AgglomerativeClustering_Merge m = merges[node - n];
      stack[used++] = m.cluster_b;
      stack[used++] = m.cluster_a;
    }
  }
  double height = 1e-6;
  for (size_t i = 0; i < count; ++i) {
    const datamunge_stats_AgglomerativeClustering_Merge m = merges[i];
    const size_t a = m.cluster_a, b = m.cluster_b;
    x[n + i] = (x[a] + x[b]) / 2;
    y[n + i] = m.distance;
    if (height < m.distance) height = m.distance;
    const double lx[] = {x[a], x[a], x[b], x[b]}, ly[] = {y[a], m.distance, m.distance, y[b]};
    status = datamunge_plot_line(plot, lx, 4, ly, 4, datamunge_text_of(""), projection_palette[0], 2);
    if (status != DATAMUNGE_OK) goto done;
  }
  status = set_labels(plot, title, datamunge_text_of("leaf order (tree traversal)"), datamunge_text_of("linkage height"));
  if (status != DATAMUNGE_OK) goto done;
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  status = datamunge_plot_PlotSettings_set_x_limits(settings, -.5, (double)n - .5);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_PlotSettings_set_y_limits(settings, -.04 * height, 1.12 * height);
done:
  datamunge_free(coordinates);
  datamunge_free(child);
  datamunge_free(stack);
  return status;
}
