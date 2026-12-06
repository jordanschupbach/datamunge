/** @file embedding_scatter.c
 *  @brief Shared embedding scatter builder for classical scaling and LLE.
 */
#include "embedding_scatter.h"

#include <datamunge/base/alloc.h>
#include <datamunge/plot/palette.h>

#include <string.h>

/** @brief Compares labels as byte strings, including any embedded zeros. */
static int compare_text(datamunge_text a, datamunge_text b) {
  const size_t n = a.size < b.size ? a.size : b.size;
  const int comparison = n ? memcmp(a.data, b.data, n) : 0;
  return comparison ? comparison : (a.size > b.size) - (a.size < b.size);
}

/** @brief Orders row indices by label using a stable merge sort. */
static const size_t* group_order(size_t* order, size_t n, const datamunge_text* labels) {
  size_t* scratch = order + n;
  for (size_t i = 0; i < n; ++i) order[i] = i;
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n;
      const size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t left = lo, right = mid, next = lo;
      while (left < mid && right < hi) {
        const size_t a = order[left], b = order[right];
        scratch[next++] = compare_text(labels[b], labels[a]) < 0 ? order[right++] : order[left++];
      }
      while (left < mid) scratch[next++] = order[left++];
      while (right < hi) scratch[next++] = order[right++];
    }
    size_t* swap = order;
    order = scratch;
    scratch = swap;
  }
  return order;
}

/** @brief Adds a scatter series per group using caller-owned coordinate workspace. */
static datamunge_status grouped_scatter(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 embedding,
    size_t cx, size_t cy, const datamunge_text* labels, double* x, double* y, bool group_markers, const char* caller) {
  const size_t n = embedding.rows;
  if (n > (size_t)PTRDIFF_MAX / (2 * sizeof(size_t)))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", caller);
  size_t* scratch = datamunge_alloc(n * 2 * sizeof(*scratch));
  if (!scratch) return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", caller);
  const size_t* order = group_order(scratch, n, labels);
  datamunge_status status = DATAMUNGE_OK;
  for (size_t begin = 0, group = 0; begin < n; ++group) {
    const datamunge_text label = labels[order[begin]];
    size_t end = begin;
    do {
      const size_t index = order[end];
      x[end - begin] = datamunge_cmat_f64_get(embedding, index, cx);
      y[end - begin] = datamunge_cmat_f64_get(embedding, index, cy);
      ++end;
    } while (end < n && compare_text(label, labels[order[end]]) == 0);
    status = datamunge_plot_points(plot, x, end - begin, y, end - begin, label, datamunge_plot_class_color(group), 4);
    if (status == DATAMUNGE_OK && group_markers)
      status = datamunge_plot_marker(plot, datamunge_plot_class_marker(group));
    if (status != DATAMUNGE_OK) break;
    begin = end;
  }
  datamunge_free(scratch);
  return status;
}

datamunge_status datamunge_stats_detail_embedding_scatter(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 embedding,
    size_t dimension_x, size_t dimension_y, const datamunge_text* labels, size_t label_count, bool group_markers,
    const char* title, const char* caller) {
  const size_t n = embedding.rows, cx = dimension_x, cy = dimension_y;
  if (cx >= embedding.cols || cy >= embedding.cols)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "%s dimension index out of range", caller);
  if ((labels && label_count != n) || (!labels && label_count))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: group_labels must have one entry per fitted observation", caller);
  if (!plot || !plot->vt || (n && !embedding.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: missing plot or coordinates", caller);
  double* x = datamunge_calloc(n, 2 * sizeof(double));
  if (!x) return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", caller);
  double* y = x + n;
  datamunge_status status;
  if (labels) {
    status = grouped_scatter(plot, embedding, cx, cy, labels, x, y, group_markers, caller);
  } else {
    for (size_t i = 0; i < n; ++i) {
      x[i] = datamunge_cmat_f64_get(embedding, i, cx);
      y[i] = datamunge_cmat_f64_get(embedding, i, cy);
    }
    status = datamunge_plot_points(plot, x, n, y, n, datamunge_text_of(""), datamunge_plot_class_color(0), 4);
  }
  datamunge_free(x);
  if (status != DATAMUNGE_OK) return status;
  char x_label[32], y_label[32];
  datamunge_text_snprintf(x_label, sizeof(x_label), "Dim%zu", cx + 1);
  datamunge_text_snprintf(y_label, sizeof(y_label), "Dim%zu", cy + 1);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(x_label)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(y_label)));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title));
}
