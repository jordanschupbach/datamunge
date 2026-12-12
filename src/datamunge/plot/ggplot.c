/** @file ggplot.c
 *  @brief Native grammar-of-graphics layer replay, themes, and facet planning.
 */
#include <datamunge/plot/ggplot.h>

#include "detail/ggplot_path.h"

#include <datamunge/base/alloc.h>
#include <datamunge/plot/ggplot_distribution.h>
#include <datamunge/stats/lm.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief A selected subset of rows in a borrowed frame. */
typedef struct Rows {
  const size_t* indices; /**< Original row ids. NULL selects a prefix. */
  size_t count;          /**< Number of rows in the subset. */
} Rows;

/** @brief Storage for a selected column. */
typedef struct Column {
  datamunge_dstruct_ColumnView values; /**< Borrowed or gathered cells. */
  void* cells;                          /**< Gathered numeric or text values when needed. */
  unsigned char* valid;                 /**< Gathered null flags when needed. */
} Column;

/** @brief One label array and its optional numeric text. */
typedef struct Labels {
  datamunge_text* items;       /**< Text views in display order. */
  datamunge_text_buffer bytes; /**< Numeric label storage. */
} Labels;

/** @brief Group selections made from one panel. */
typedef struct Groups {
  const datamunge_dstruct_ColumnView* key; /**< Grouping key, or NULL for one ungrouped selection. */
  Rows panel;                              /**< Original panel selection. */
  datamunge_plot_GGGroups ordered;         /**< Group membership in ascending key order. */
} Groups;

/** @brief Original grammar-of-graphics palette in cycling order. */
static const datamunge_plot_RGB default_palette[] = {
  {248,118,109,1},{124,174,0,1},{0,191,196,1},{199,124,255,1},
  {231,107,243,1},{0,176,246,1},{245,133,24,1},{148,148,148,1}
};

/** @brief Reports failure to allocate scratch for a panel. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate ggplot panel scratch");
}

/** @brief Caps a text length for its use as a format precision. */
static int precision(datamunge_text text) {
  return text.size > INT_MAX ? INT_MAX : (int)text.size;
}

/** @brief Finds a named column without making a copy or touching unrelated columns. */
static datamunge_status lookup(const datamunge_plot_GGFrame* frame, datamunge_text name,
    const datamunge_dstruct_ColumnView** out) {
  if (name.size && !name.data) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ggplot: missing column name bytes");
  for (size_t i = 0; i < frame->n_columns; ++i) {
    const datamunge_plot_GGColumn* column = &frame->columns[i];
    if (column->name.size != name.size || (name.size && (!column->name.data ||
        memcmp(column->name.data, name.data, name.size)))) continue;
    const datamunge_dstruct_ColumnView* values = &column->values;
    if (values->size != frame->n_rows ||
        (values->size && (values->is_string ? !values->strings : !values->numbers)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ggplot: column has invalid storage");
    *out = values;
    return DATAMUNGE_OK;
  }
  return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "DataFrame missing column: %.*s",
      precision(name), name.data ? name.data : "");
}

/** @brief Finds a required numeric mapping with the original geom diagnostic. */
static datamunge_status numeric(const datamunge_plot_GGFrame* frame, datamunge_text name, const char* geom,
    const datamunge_dstruct_ColumnView** out) {
  if (!name.size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: aesthetic mapping is missing a required column", geom);
  DATAMUNGE_TRY(lookup(frame, name, out));
  if ((*out)->is_string)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: column \"%.*s\" must be numeric", geom, precision(name), name.data);
  return DATAMUNGE_OK;
}

/** @brief Releases a gathered column without freeing borrowed cells. */
static void column_free(Column* column) {
  datamunge_free(column->valid);
  datamunge_free(column->cells);
}

/** @brief Borrows prefix cells or gathers a selected subset, optionally retaining null flags. */
static datamunge_status pick(const datamunge_dstruct_ColumnView* source, Rows rows, bool with_valid, Column* out) {
  out->values = *source;
  out->values.size = rows.count;
  if (!rows.indices || !rows.count) return DATAMUNGE_OK;
  const size_t width = source->is_string ? sizeof(datamunge_text) : sizeof(double);
  if (rows.count > SIZE_MAX / width) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ggplot: too many selected rows");
  out->cells = datamunge_alloc(rows.count * width);
  if (!out->cells) return no_memory();
  if (source->is_string) {
    datamunge_text* keys = out->cells;
    for (size_t i = 0; i < rows.count; ++i) keys[i] = source->strings[rows.indices[i]];
    out->values.strings = keys;
  } else {
    double* values = out->cells;
    for (size_t i = 0; i < rows.count; ++i) values[i] = source->numbers[rows.indices[i]];
    out->values.numbers = values;
  }
  if (with_valid && source->valid) {
    out->valid = datamunge_alloc(rows.count);
    if (!out->valid) return no_memory();
    for (size_t i = 0; i < rows.count; ++i) out->valid[i] = source->valid[rows.indices[i]];
  }
  out->values.valid = out->valid;
  return DATAMUNGE_OK;
}

/** @brief Splits a selected panel by a named column and returns original row ids. */
static datamunge_status split(const datamunge_plot_GGFrame* frame, Rows rows, datamunge_text key, Groups* out) {
  out->panel = rows;
  if (!key.size) {
    out->ordered.count = 1;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(lookup(frame, key, &out->key));
  Column column = {0};
  datamunge_status status = pick(out->key, rows, true, &column);
  if (status == DATAMUNGE_OK) status = datamunge_plot_gg_groups(&column.values, &out->ordered);
  column_free(&column);
  if (status == DATAMUNGE_OK && rows.indices && out->ordered.offsets) {
    const size_t n = out->ordered.offsets[out->ordered.count];
    for (size_t i = 0; i < n; ++i) out->ordered.rows[i] = rows.indices[out->ordered.rows[i]];
  }
  return status;
}

/** @brief Returns one group as a selection over the whole frame. */
static Rows group_rows(const Groups* groups, size_t g) {
  if (!groups->key) return groups->panel;
  const size_t start = groups->ordered.offsets[g];
  return (Rows){groups->ordered.rows + start, groups->ordered.offsets[g + 1] - start};
}

/** @brief Writes one label into an existing buffer and returns its byte size. */
static datamunge_status format_number(double value, datamunge_plot_GGFormat format, void* user,
    datamunge_text_buffer* buffer) {
  if (format) DATAMUNGE_TRY(format(value, user, buffer));
  else datamunge_text_appendf(buffer, "%g", value);
  return buffer->failed ? no_memory() : DATAMUNGE_OK;
}

/** @brief Releases temporary label views and any formatted numeric bytes. */
static void labels_free(Labels* labels) {
  datamunge_free(labels->items);
  datamunge_text_buffer_free(&labels->bytes);
}

/** @brief Gets label text for an ordered group or a directly selected column. */
static datamunge_status make_labels(const datamunge_dstruct_ColumnView* key, const size_t* rows,
    const size_t* offsets, size_t n, datamunge_plot_GGFormat format, void* user, Labels* out) {
  if (!n) return DATAMUNGE_OK;
  if (n > SIZE_MAX / sizeof(datamunge_text)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ggplot: too many labels");
  out->items = datamunge_alloc(n * sizeof(*out->items));
  if (!out->items) return no_memory();
  for (size_t i = 0; i < n; ++i) {
    const size_t at = offsets ? offsets[i] : i;
    const size_t row = rows ? rows[at] : at;
    if (key->is_string) out->items[i] = key->strings[row];
    else {
      const size_t start = out->bytes.size;
      DATAMUNGE_TRY(format_number(key->numbers[row], format, user, &out->bytes));
      out->items[i] = (datamunge_text){NULL,out->bytes.size - start};
    }
  }
  if (!key->is_string && out->bytes.data) {
    size_t start = 0;
    for (size_t i = 0; i < n; ++i) {
      out->items[i].data = out->bytes.data + start;
      start += out->items[i].size;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Draws count bars or categorical column-height bars. */
static datamunge_status categorical(datamunge_plot_PlotBuilder* plot, const datamunge_dstruct_ColumnView* key,
    Rows rows, bool counts, const double* heights, datamunge_plot_RGB color, const datamunge_plot_GGSpec* spec) {
  if (key->is_string && !rows.indices) {
    return counts ? datamunge_plot_gg_bar(plot, key->strings, rows.count, color)
        : datamunge_plot_gg_col_labels(plot, key->strings, heights, rows.count, color);
  }
  Labels names = {0};
  datamunge_status status = make_labels(key, rows.indices, NULL, rows.count, spec->format, spec->user, &names);
  if (status == DATAMUNGE_OK) {
    status = counts ? datamunge_plot_gg_bar(plot, names.items, rows.count, color)
        : datamunge_plot_gg_col_labels(plot, names.items, heights, rows.count, color);
  }
  labels_free(&names);
  return status;
}

/** @brief Draws the geom that counts raw formatted x keys. */
static datamunge_status bars(datamunge_plot_PlotBuilder* plot, const datamunge_plot_GGFrame* frame,
    Rows rows, const datamunge_plot_GGSpec* spec, datamunge_plot_RGB color) {
  if (!spec->x.size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "geom_bar: aes(x=...) is required");
  const datamunge_dstruct_ColumnView* x;
  DATAMUNGE_TRY(lookup(frame, spec->x, &x));
  return categorical(plot, x, rows, true, NULL, color, spec);
}

/** @brief Draws the geom that uses mapped y as the bar height. */
static datamunge_status columns(datamunge_plot_PlotBuilder* plot, const datamunge_plot_GGFrame* frame,
    Rows rows, const datamunge_plot_GGSpec* spec, datamunge_plot_RGB color) {
  if (!spec->x.size || !spec->y.size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "geom_col: aes(x=..., y=...) is required");
  const datamunge_dstruct_ColumnView *x, *y;
  DATAMUNGE_TRY(numeric(frame, spec->y, "geom_col", &y));
  DATAMUNGE_TRY(lookup(frame, spec->x, &x));
  Column heights = {0}, positions = {0};
  datamunge_status status = pick(y, rows, false, &heights);
  if (status == DATAMUNGE_OK && x->is_string)
    status = categorical(plot, x, rows, false, heights.values.numbers, color, spec);
  else if (status == DATAMUNGE_OK) {
    status = pick(x, rows, false, &positions);
    if (status == DATAMUNGE_OK)
      status = datamunge_plot_bars(plot, positions.values.numbers, rows.count, heights.values.numbers,
          rows.count, (datamunge_text){0}, color, .8);
  }
  column_free(&positions);
  column_free(&heights);
  return status;
}

/** @brief Draws a geom whose coordinates are all numeric and do not split into groups. */
static datamunge_status numeric_layer(datamunge_plot_PlotBuilder* plot, const datamunge_plot_GGFrame* frame,
    Rows rows, const datamunge_plot_GGSpec* spec, const datamunge_plot_GGLayer* layer, PathOrder* order) {
  const bool ribbon = layer->kind == DATAMUNGE_PLOT_GG_RIBBON;
  const bool area = layer->kind == DATAMUNGE_PLOT_GG_AREA;
  const char* name = area ? "geom_area" : ribbon ? "geom_ribbon" :
      layer->kind == DATAMUNGE_PLOT_GG_HISTOGRAM ? "geom_histogram" : "geom_density";
  const datamunge_dstruct_ColumnView *keys, *second = NULL, *third = NULL;
  DATAMUNGE_TRY(numeric(frame, spec->x, name, &keys));
  if (area || ribbon) DATAMUNGE_TRY(numeric(frame, ribbon ? layer->lower : spec->y, name, &second));
  if (ribbon) DATAMUNGE_TRY(numeric(frame, layer->upper, name, &third));
  Column x = {0}, y = {0}, upper = {0};
  datamunge_status status = pick(keys, rows, false, &x);
  if (status == DATAMUNGE_OK && second) status = pick(second, rows, false, &y);
  if (status == DATAMUNGE_OK && third) status = pick(third, rows, false, &upper);
  if (status == DATAMUNGE_OK) {
    const double* xv = x.values.numbers;
    switch (layer->kind) {
      case DATAMUNGE_PLOT_GG_AREA:
        status = datamunge_plot_gg_draw_path(plot, (Path){xv,y.values.numbers,NULL,rows.count,{0},layer->color,0},
            AREA, order);
        break;
      case DATAMUNGE_PLOT_GG_RIBBON:
        status = datamunge_plot_gg_draw_path(plot,
            (Path){xv,y.values.numbers,upper.values.numbers,rows.count,{0},layer->color,0}, RIBBON, order);
        break;
      case DATAMUNGE_PLOT_GG_HISTOGRAM:
        status = rows.count ? datamunge_plot_hist_layer(plot, xv, rows.count, layer->bins, (datamunge_text){0}, layer->color)
            : datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "geom_histogram: data must not be empty");
        break;
      default:
        status = datamunge_plot_gg_density(plot, datamunge_cvec_f64_of(xv, rows.count), layer->color);
        break;
    }
  }
  column_free(&upper);
  column_free(&y);
  column_free(&x);
  return status;
}

/** @brief Chooses the layer color unless two or more groups require a palette. */
static datamunge_plot_RGB series_color(const datamunge_plot_GGSpec* spec, datamunge_plot_RGB color, size_t n, size_t i) {
  if (n < 2) return color;
  if (spec->n_colors) return spec->palette[i % spec->n_colors];
  return default_palette[i % (sizeof(default_palette) / sizeof(*default_palette))];
}

/** @brief Fits a native two-column regression and evaluates it at the predictor extrema. */
static datamunge_status fit_line(const double* x, const double* y, size_t n, const double at[2], double fitted[2]) {
  if (n > SIZE_MAX / sizeof(double) / 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "geom_smooth: too many rows");
  double* data = datamunge_alloc(2 * n * sizeof(*data));
  if (!data) return no_memory();
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < n; ++i) {
    if (!isfinite(x[i]) || !isfinite(y[i])) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "geom_smooth: inputs must be finite");
      break;
    }
    data[2*i] = 1;
    data[2*i+1] = x[i];
  }
  if (status == DATAMUNGE_OK) {
    const datamunge_stats_LmDesign design = {n,2,data,NULL,NULL,NULL};
    datamunge_stats_LmFit fit = {0};
    status = datamunge_stats_lm_fit(&design, y, y, NULL, data, 1, (datamunge_linalg_SolverOptions){0}, 0, &fit);
    if (status == DATAMUNGE_OK) {
      const double endpoints[] = {1,at[0],1,at[1]};
      status = datamunge_stats_lm_predict(endpoints, 2, 2, fit.coefficients, fit.xtx_inverse, fit.sigma2,
          fit.degrees_of_freedom, DATAMUNGE_STATS_PREDICTION_INTERVAL_NONE, .95, fitted, NULL, NULL, NULL);
    }
    datamunge_stats_LmFit_free(&fit);
  }
  datamunge_free(data);
  return status;
}

/** @brief Draws one smooth through the original predictor extrema. */
static datamunge_status smooth(datamunge_plot_PlotBuilder* plot, const double* x, const double* y, size_t n,
    const datamunge_plot_GGSpec* spec, datamunge_text label, datamunge_plot_RGB color) {
  double at[] = {x[0],x[0]}, fitted[2];
  for (size_t i = 1; i < n; ++i) {
    if (x[i] < at[0]) at[0] = x[i];
    if (at[1] < x[i]) at[1] = x[i];
  }
  if (spec->smooth) DATAMUNGE_TRY(spec->smooth(x, y, n, at, fitted, spec->user));
  else DATAMUNGE_TRY(fit_line(x,y,n,at,fitted));
  return datamunge_plot_line(plot, at, 2, fitted, 2, label, color, 2.0);
}

/** @brief Draws grouped point, line and smooth layers with independent color cycling. */
static datamunge_status grouped_xy(datamunge_plot_PlotBuilder* plot, const datamunge_plot_GGFrame* frame,
    const Groups* groups, const datamunge_plot_GGSpec* spec, const datamunge_plot_GGLayer* layer, PathOrder* order) {
  const size_t n = groups->ordered.count;
  if (!n) return DATAMUNGE_OK;
  const bool fitted = layer->kind == DATAMUNGE_PLOT_GG_SMOOTH;
  const bool points = layer->kind == DATAMUNGE_PLOT_GG_POINT;
  const char* name = fitted ? "geom_smooth" : points ? "geom_point" : "geom_line";
  const datamunge_dstruct_ColumnView *xs, *ys;
  DATAMUNGE_TRY(numeric(frame, spec->x, name, &xs));
  DATAMUNGE_TRY(numeric(frame, spec->y, name, &ys));
  size_t color_index = 0;
  for (size_t i = 0; i < n; ++i) {
    const Rows rows = group_rows(groups, i);
    if (fitted && rows.count < 2) continue;
    datamunge_text_buffer text = {0};
    datamunge_text label = {0};
    datamunge_status status = DATAMUNGE_OK;
    if (groups->key) {
      const size_t row = rows.indices[0];
      if (groups->key->is_string) label = groups->key->strings[row];
      else {
        status = format_number(groups->key->numbers[row], spec->format, spec->user, &text);
        label = datamunge_text_n(text.data, text.size);
      }
    }
    Column x = {0}, y = {0};
    if (status == DATAMUNGE_OK) status = pick(xs, rows, false, &x);
    if (status == DATAMUNGE_OK) status = pick(ys, rows, false, &y);
    if (status == DATAMUNGE_OK) {
      const datamunge_plot_RGB c = series_color(spec, layer->color, n, color_index++);
      const double *xx = x.values.numbers, *yy = y.values.numbers;
      if (points) status = datamunge_plot_points(plot, xx, rows.count, yy, rows.count, label, c, layer->size);
      else if (fitted) status = smooth(plot, xx, yy, rows.count, spec, label, c);
      else status = datamunge_plot_gg_draw_path(plot, (Path){xx,yy,NULL,rows.count,label,c,layer->size},
          LINE, groups->key ? NULL : order);
    }
    column_free(&y);
    column_free(&x);
    datamunge_text_buffer_free(&text);
    DATAMUNGE_TRY(status);
  }
  return DATAMUNGE_OK;
}

/** @brief Draws grouped Tukey boxes with optional x-group labels. */
static datamunge_status boxes(datamunge_plot_PlotBuilder* plot, const datamunge_plot_GGFrame* frame,
    const Groups* groups, const datamunge_plot_GGSpec* spec, const datamunge_plot_GGLayer* layer) {
  const size_t n = groups->ordered.count;
  if (!n) return datamunge_plot_x_tick_labels(plot, NULL, 0);
  const datamunge_dstruct_ColumnView* y;
  DATAMUNGE_TRY(numeric(frame, spec->y, "geom_boxplot", &y));
  if (!groups->key && !groups->panel.indices) {
    const datamunge_cvec_f64 single = datamunge_cvec_f64_of(y->numbers, groups->panel.count);
    return datamunge_plot_boxplot(plot, &single, 1, NULL, 0, layer->color);
  }
  if (n > SIZE_MAX / sizeof(datamunge_cvec_f64))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "geom_boxplot: too many groups");
  const Rows rows = groups->key
      ? (Rows){groups->ordered.rows, groups->ordered.offsets[n]} : groups->panel;
  Column selected = {0};
  Labels names = {0};
  datamunge_cvec_f64* samples = datamunge_alloc(n * sizeof(*samples));
  datamunge_status status = samples ? pick(y, rows, false, &selected) : no_memory();
  if (status == DATAMUNGE_OK && groups->key)
    status = make_labels(groups->key, rows.indices, groups->ordered.offsets, n, spec->format, spec->user, &names);
  if (status == DATAMUNGE_OK) {
    size_t start = 0;
    for (size_t i = 0; i < n; ++i) {
      const size_t length = group_rows(groups, i).count;
      samples[i] = datamunge_cvec_f64_of(length ? selected.values.numbers + start : NULL, length);
      start += length;
    }
    status = datamunge_plot_boxplot(plot, samples, n, names.items, groups->key ? n : 0, layer->color);
  }
  datamunge_free(samples);
  labels_free(&names);
  column_free(&selected);
  return status;
}

/** @brief Dispatches a layer, using the correct grouping key for each geom. */
static datamunge_status draw_layer(datamunge_plot_PlotBuilder* plot, const datamunge_plot_GGFrame* frame,
    Rows rows, const datamunge_plot_GGSpec* spec, const datamunge_plot_GGLayer* layer, PathOrder* order) {
  switch (layer->kind) {
    case DATAMUNGE_PLOT_GG_POINT:
    case DATAMUNGE_PLOT_GG_LINE:
    case DATAMUNGE_PLOT_GG_SMOOTH:
    case DATAMUNGE_PLOT_GG_BOXPLOT: {
      const bool box = layer->kind == DATAMUNGE_PLOT_GG_BOXPLOT;
      if (box && !spec->y.size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "geom_boxplot: aes(y=...) is required");
      Groups groups = {0};
      datamunge_status status = split(frame, rows, box ? spec->x : spec->group, &groups);
      if (status == DATAMUNGE_OK) {
        status = box ? boxes(plot, frame, &groups, spec, layer) : grouped_xy(plot, frame, &groups, spec, layer, order);
      }
      datamunge_plot_GGGroups_free(&groups.ordered);
      return status;
    }
    case DATAMUNGE_PLOT_GG_BAR: return bars(plot, frame, rows, spec, layer->color);
    case DATAMUNGE_PLOT_GG_COL: return columns(plot, frame, rows, spec, layer->color);
    case DATAMUNGE_PLOT_GG_HISTOGRAM:
    case DATAMUNGE_PLOT_GG_AREA:
    case DATAMUNGE_PLOT_GG_RIBBON:
    case DATAMUNGE_PLOT_GG_DENSITY: return numeric_layer(plot, frame, rows, spec, layer, order);
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ggplot: unknown layer");
}

/** @brief Applies a GGPlot theme to the finished panel settings. */
static void apply_theme(datamunge_plot_PlotSettings* settings, datamunge_plot_GGTheme theme) {
  const datamunge_plot_RGB white = {255,255,255,1}, dark = {17,24,39,1};
  switch (theme) {
    case DATAMUNGE_PLOT_GG_MINIMAL:
      settings->background = white;
      settings->grid_color = (datamunge_plot_RGB){229,231,235,1};
      settings->axis_color = (datamunge_plot_RGB){156,163,175,1};
      settings->show_grid = true;
      break;
    case DATAMUNGE_PLOT_GG_BW:
      settings->background = white;
      settings->grid_color = (datamunge_plot_RGB){209,213,219,1};
      settings->axis_color = dark;
      settings->show_grid = true;
      break;
    case DATAMUNGE_PLOT_GG_CLASSIC:
      settings->background = white;
      settings->axis_color = dark;
      settings->show_grid = false;
      break;
    case DATAMUNGE_PLOT_GG_GRAY: break;
  }
}

datamunge_status datamunge_plot_gg_panel(datamunge_plot_PlotBuilder* plot, const datamunge_plot_GGFrame* frame,
    const size_t* rows, size_t count, const datamunge_plot_GGSpec* spec, datamunge_text panel_title) {
  if (!plot || !frame || !spec || (frame->n_columns && !frame->columns) || (spec->n_layers && !spec->layers) ||
      (spec->n_colors && !spec->palette))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ggplot: missing frame or panel configuration");
  if (!rows && count > frame->n_rows) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "ggplot: row index out of range");
  if (rows) {
    for (size_t i = 0; i < count; ++i)
      if (rows[i] >= frame->n_rows) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "ggplot: row index out of range");
  }
  const Rows selected = {rows,count};
  PathOrder order = {0};
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < spec->n_layers && status == DATAMUNGE_OK; ++i)
    status = draw_layer(plot, frame, selected, spec, &spec->layers[i], rows ? NULL : &order);
  datamunge_free(order.rows);
  DATAMUNGE_TRY(status);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, spec->title.size ? spec->title : panel_title));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, spec->x_label.size ? spec->x_label : spec->x));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, spec->y_label.size ? spec->y_label : spec->y));
  apply_theme(datamunge_plot_settings(plot), spec->theme);
  return DATAMUNGE_OK;
}

void datamunge_plot_GGFacets_free(datamunge_plot_GGFacets* facets) {
  if (!facets) return;
  datamunge_plot_GGGroups_free(&facets->groups);
  datamunge_free(facets->labels);
  datamunge_text_buffer_free(&facets->numeric_text);
  *facets = (datamunge_plot_GGFacets){0};
}

datamunge_status datamunge_plot_gg_facets(const datamunge_plot_GGFrame* frame, datamunge_text column, size_t cols,
    datamunge_plot_GGFormat format, void* user, datamunge_plot_GGFacets* out) {
  if (!frame || (frame->n_columns && !frame->columns) || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ggplot: missing frame or facet output");
  const datamunge_dstruct_ColumnView* key = NULL;
  DATAMUNGE_TRY(lookup(frame, column, &key));
  datamunge_plot_GGFacets result = {0};
  DATAMUNGE_TRY(datamunge_plot_gg_groups(key, &result.groups));
  const size_t count = result.groups.count;
  Labels names = {0};
  const datamunge_status status = make_labels(key, result.groups.rows, result.groups.offsets, count, format, user, &names);
  result.labels = names.items;
  result.numeric_text = names.bytes;
  if (status == DATAMUNGE_OK) {
    if (count) {
      result.cols = cols ? cols : (size_t)ceil(sqrt((double)count));
      result.rows = count / result.cols + (count % result.cols != 0);
    }
    *out = result;
  } else datamunge_plot_GGFacets_free(&result);
  return status;
}
