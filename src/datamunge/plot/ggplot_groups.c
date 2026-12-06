/** @file ggplot_groups.c
 *  @brief Native sorted grouping and discrete bar layers.
 */
#include <datamunge/plot/ggplot_groups.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Reports a group table that would exceed available address space. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ggplot: too many rows");
}

/** @brief Reports an allocation failure for discrete groups or bars. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate ggplot groups");
}

/** @brief Returns whether two rows have equal values in the validated key column. */
static bool equal_key(const datamunge_dstruct_ColumnView* key, size_t a, size_t b) {
  if (!key->is_string) return key->numbers[a] == key->numbers[b];
  const datamunge_text x = key->strings[a], y = key->strings[b];
  return x.size == y.size && (!x.size || memcmp(x.data, y.data, x.size) == 0);
}

void datamunge_plot_GGGroups_free(datamunge_plot_GGGroups* groups) {
  if (!groups) return;
  datamunge_free(groups->offsets);
  datamunge_free(groups->rows);
  *groups = (datamunge_plot_GGGroups){0};
}

datamunge_status datamunge_plot_gg_groups(const datamunge_dstruct_ColumnView* key, datamunge_plot_GGGroups* out) {
  if (!key || !out || (key->size && (key->is_string ? !key->strings : !key->numbers)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ggplot: missing keys or output");
  const size_t n = key->size;
  if (n >= SIZE_MAX / sizeof(size_t)) return too_large();
  for (size_t i = 0; i < n; ++i) {
    if (key->valid && !key->valid[i])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ggplot: grouping column contains null");
    if (key->is_string && key->strings[i].size && !key->strings[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ggplot: missing key bytes");
  }
  datamunge_plot_GGGroups result = {0};
  if (!n) {
    *out = result;
    return DATAMUNGE_OK;
  }
  result.rows = datamunge_alloc(n * sizeof(*result.rows));
  result.offsets = datamunge_alloc((n + 1) * sizeof(*result.offsets));
  if (!result.rows || !result.offsets) {
    datamunge_plot_GGGroups_free(&result);
    return no_memory();
  }
  const datamunge_status status = datamunge_dstruct_frame_order(key, NULL, 1, n, result.rows);
  if (status != DATAMUNGE_OK) {
    datamunge_plot_GGGroups_free(&result);
    return status;
  }
  size_t at = 0;
  for (; at < n; ++at) {
    const size_t row = result.rows[at];
    if (!key->is_string && isnan(key->numbers[row])) break;
    if (!at || !equal_key(key, result.rows[at - 1], row)) result.offsets[result.count++] = at;
  }
  result.offsets[result.count] = at;
  *out = result;
  return DATAMUNGE_OK;
}

/** @brief Draws bar heights at consecutive integer positions and labels the ticks. */
static datamunge_status labeled_bars(datamunge_plot_PlotBuilder* plot, const datamunge_text* keys,
    const double* heights, size_t n, datamunge_plot_RGB color) {
  if (!n) return datamunge_plot_bars(plot, NULL, 0, NULL, 0, (datamunge_text){0}, color, .9);
  if (n > SIZE_MAX / sizeof(double)) return too_large();
  double* positions = datamunge_alloc(n * sizeof(*positions));
  if (!positions) return no_memory();
  for (size_t i = 0; i < n; ++i) positions[i] = (double)i;
  datamunge_status status = datamunge_plot_bars(plot, positions, n, heights, n, (datamunge_text){0}, color, .9);
  datamunge_free(positions);
  if (status == DATAMUNGE_OK) status = datamunge_plot_x_tick_labels(plot, keys, n);
  return status;
}

datamunge_status datamunge_plot_gg_col_labels(datamunge_plot_PlotBuilder* plot, const datamunge_text* keys,
    const double* heights, size_t count, datamunge_plot_RGB color) {
  if (!plot || (count && (!keys || !heights)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "geom_col: missing plot, heights or keys");
  return labeled_bars(plot, keys, heights, count, color);
}

datamunge_status datamunge_plot_gg_bar(datamunge_plot_PlotBuilder* plot, const datamunge_text* keys,
    size_t count, datamunge_plot_RGB color) {
  if (!plot || (count && !keys)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "geom_bar: missing plot or keys");
  const datamunge_dstruct_ColumnView column = {1,count,NULL,keys,NULL};
  datamunge_plot_GGGroups groups;
  DATAMUNGE_TRY(datamunge_plot_gg_groups(&column, &groups));
  const size_t n = groups.count;
  datamunge_status status;
  if (n > SIZE_MAX / sizeof(datamunge_text) || n > SIZE_MAX / sizeof(double)) status = too_large();
  else {
    datamunge_text* names = n ? datamunge_alloc(n * sizeof(*names)) : NULL;
    double* heights = n ? datamunge_alloc(n * sizeof(*heights)) : NULL;
    if (n && (!names || !heights)) status = no_memory();
    else {
      for (size_t i = 0; i < n; ++i) {
        names[i] = keys[groups.rows[groups.offsets[i]]];
        heights[i] = (double)(groups.offsets[i + 1] - groups.offsets[i]);
      }
      status = labeled_bars(plot, names, heights, n, color);
    }
    datamunge_free(heights);
    datamunge_free(names);
  }
  datamunge_plot_GGGroups_free(&groups);
  return status;
}
