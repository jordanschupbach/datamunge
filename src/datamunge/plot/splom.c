/** @file splom.c
 *  @brief Pairs matrix panel dispatch, shared geometry, palettes, and full-grid rendering.
 */
#include <datamunge/plot/splom.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/splom_distribution.h>
#include <datamunge/plot/splom_numeric.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief Tableau 10 palette used for groups and categorical levels. */
static const datamunge_plot_RGB default_colors[] = {
  {78,121,167,1}, {242,142,43,1}, {225,87,89,1}, {118,183,178,1}, {89,161,79,1},
  {237,201,72,1}, {176,122,161,1}, {255,157,167,1}, {156,117,95,1}, {186,176,172,1}
};

/** @brief Width, height and left margin shared by the cells of one matrix. */
typedef struct Geometry {
  size_t width;  /**< Logical panel width. */
  size_t height; /**< Logical panel height. */
  double left;   /**< Shared margin for vertical category labels. */
} Geometry;

datamunge_plot_SplomSpec datamunge_plot_splom_defaults(void) {
  datamunge_plot_SplomSpec spec = {0};
  spec.width = spec.height = 960;
  spec.dpi = 96;
  spec.color = (datamunge_plot_RGB){37,99,235,1};
  spec.marker_size = 2.5;
  spec.diagonal = DATAMUNGE_PLOT_SPLOM_DENSITY;
  spec.bins = 10;
  spec.span = .75;
  spec.prediction_level = .95;
  spec.show_grid = true;
  return spec;
}

const datamunge_plot_RGB* datamunge_plot_splom_default_palette(size_t* count) {
  if (count) *count = sizeof(default_colors) / sizeof(*default_colors);
  return default_colors;
}

/** @brief Reports an unrepresentable allocation size. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Splom: matrix is too large");
}

/** @brief Reports a setup allocation failure. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate Splom matrix");
}

/** @brief Validates the matrix shape and referenced palettes. */
static datamunge_status validate(const datamunge_plot_SplomSpec* spec) {
  if (!spec || !spec->columns || spec->n_columns < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::create: a pairs plot needs at least two columns");
  DATAMUNGE_TRY(datamunge_plot_splom_check_options(spec));
  if ((spec->title.size && !spec->title.data) || (spec->group_name.size && !spec->group_name.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom: missing title or group name");
  if ((spec->n_groups && spec->n_rows && !spec->groups) || (spec->n_group_colors && !spec->group_colors) ||
      (spec->n_point_colors && !spec->point_colors) || (spec->n_factor_colors && !spec->factor_colors) ||
      (spec->n_level_colors && !spec->level_colors))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::panel: missing palette or group indices");
  return DATAMUNGE_OK;
}

/** @brief Calculates the shared panel dimensions and limits label width to ten bytes. */
static datamunge_status geometry(const datamunge_plot_SplomSpec* spec, Geometry* out) {
  size_t longest = 0;
  for (size_t i = 0; i < spec->n_columns && longest < 10; ++i) {
    const datamunge_plot_SplomColumn* c = spec->columns + i;
    if (!c->categorical) continue;
    if (c->n_levels && !c->levels)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::panel: missing category labels");
    for (size_t j = 0; j < c->n_levels; ++j) {
      const size_t bytes = c->levels[j].size;
      if (bytes > longest) longest = bytes < 10 ? bytes : 10;
    }
  }
  const size_t band = spec->title.size ? DATAMUNGE_PLOT_LAYOUT_TITLE_BAND : 0;
  const size_t width = spec->width / spec->n_columns;
  const size_t height = (spec->height > band ? spec->height - band : 1) / spec->n_columns;
  const double left = (double)longest * 5.0 + 10.0;
  *out = (Geometry){width ? width : 1, height ? height : 1, left > 44 ? left : 44};
  return DATAMUNGE_OK;
}

/** @brief Sets blank plot headings and the shared pairs-panel style. */
static datamunge_status prepare(datamunge_plot_PlotBuilder* plot, Geometry g, bool show_grid) {
  if (!plot || !plot->vt)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::panel: missing plot");
  datamunge_plot_PlotSettings* s = datamunge_plot_settings(plot);
  datamunge_plot_PlotSettings_set_size(s, g.width, g.height);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_margins(s, g.left, 12, 8, 28));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_tick_font_size(s, 9));
  s->pretty_ticks = true;
  s->show_grid = show_grid;
  const datamunge_text empty = {0};
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, empty));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, empty));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, empty);
}

/** @brief Borrowed palette with its cycling length. */
typedef struct Palette {
  const datamunge_plot_RGB* colors; /**< Ordered colors. */
  size_t count;                     /**< Length of the cycle. */
} Palette;

/** @brief Returns the caller's cycle or the built-in Tableau palette. */
static Palette palette(const datamunge_plot_RGB* colors, size_t count) {
  if (!count) colors = datamunge_plot_splom_default_palette(&count);
  return (Palette){colors,count};
}

/** @brief Compares a named category's codes with the caller's one-based factor. */
static bool matches_factor(const datamunge_plot_SplomSpec* s, const datamunge_plot_SplomCategory* c) {
  if (!s->factor || !s->n_rows || !c->codes) return false;
  for (size_t i = 0; i < s->n_rows; ++i) {
    const size_t code = c->codes[i] < 0 ? 0 : (size_t)c->codes[i] + 1;
    if (code != (s->factor[i] > 0 ? (size_t)s->factor[i] : 0)) return false;
  }
  return true;
}

/** @brief Allocates per-level colors in the factor, named group, or level palette order. */
static datamunge_status fills(const datamunge_plot_SplomSpec* s, const datamunge_plot_SplomCategory* c,
    datamunge_plot_RGB** out) {
  *out = NULL;
  if (!c->n_levels) return DATAMUNGE_OK;
  if (c->n_levels > SIZE_MAX / sizeof(datamunge_plot_RGB)) return too_large();
  Palette source;
  if (s->n_factor_colors && matches_factor(s,c)) source = palette(s->factor_colors,s->n_factor_colors);
  else if (c->name.data && s->group_name.size && s->group_name.size == c->name.size &&
      memcmp(s->group_name.data,c->name.data,c->name.size) == 0) source = palette(s->group_colors,s->n_group_colors);
  else source = palette(s->level_colors,s->n_level_colors);
  datamunge_plot_RGB* colors = datamunge_alloc(c->n_levels * sizeof(*colors));
  if (!colors) return no_memory();
  for (size_t i = 0; i < c->n_levels; ++i) {
    colors[i] = source.colors[i % source.count];
    colors[i].alpha = .75;
  }
  *out = colors;
  return DATAMUNGE_OK;
}

/** @brief Adapts one matrix column to the categorical panel kernels. */
static datamunge_plot_SplomCategory category(const datamunge_plot_SplomColumn* c) {
  return (datamunge_plot_SplomCategory){c->codes,c->levels,c->n_levels,c->name};
}

/** @brief Adapts one numeric column with grouping only when row colors are absent. */
static datamunge_plot_SplomDistribution distribution(const datamunge_plot_SplomSpec* s,
    const datamunge_plot_SplomColumn* c) {
  const bool grouped = s->n_groups && !s->n_point_colors;
  const Palette colors = palette(s->group_colors, s->n_group_colors);
  return (datamunge_plot_SplomDistribution){c->values,s->n_rows,c->name,s->groups,grouped ? s->n_groups : 0,
      grouped ? colors.colors : NULL, grouped ? colors.count : 0, s->color};
}

/** @brief Resolves a diagonal before any off-diagonal pair processing. */
static datamunge_status draw_diagonal(datamunge_plot_PlotBuilder* plot, const datamunge_plot_SplomSpec* spec,
    const datamunge_plot_SplomColumn* column) {
  if (spec->diagonal == DATAMUNGE_PLOT_SPLOM_NAMES) {
    datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
    settings->hide_axes = true;
    settings->show_grid = false;
    return datamunge_plot_text(plot,.5,.5,column->name,(datamunge_plot_RGB){55,65,81,1},14,.5);
  }
  if (!column->categorical) {
    const datamunge_plot_SplomDistribution numeric = distribution(spec,column);
    return datamunge_plot_splom_distribution(plot,&numeric,spec->diagonal == DATAMUNGE_PLOT_SPLOM_DENSITY,spec->bins);
  }
  const datamunge_plot_SplomCategory c = category(column);
  datamunge_plot_RGB* colors;
  DATAMUNGE_TRY(fills(spec,&c,&colors));
  const datamunge_status status = datamunge_plot_splom_category(plot,&c,spec->n_rows,colors);
  datamunge_free(colors);
  return status;
}

/** @brief Dispatches a cell over a precomputed geometry. */
static datamunge_status draw(datamunge_plot_PlotBuilder* plot, const datamunge_plot_SplomSpec* spec,
    size_t row, size_t col, Geometry geo) {
  DATAMUNGE_TRY(prepare(plot, geo, spec->show_grid));
  const datamunge_plot_SplomColumn* x = spec->columns + col;
  const datamunge_plot_SplomColumn* y = spec->columns + row;
  if (row == col) return draw_diagonal(plot,spec,x);
  if (!x->categorical && !y->categorical) {
    const Palette colors = palette(spec->group_colors,spec->n_group_colors);
    const datamunge_plot_SplomPairs p = {x->values,y->values,spec->n_rows,x->name,y->name,spec->groups,spec->n_groups,
        colors.colors,colors.count,spec->point_colors,spec->n_point_colors,spec->color,spec->marker_size};
    return row < col ? datamunge_plot_splom_smooth(plot,&p,spec->span,spec->prediction_level)
                     : datamunge_plot_splom_contours(plot,&p);
  }
  if (x->categorical && y->categorical) {
    const datamunge_plot_SplomCategory a = category(x), b = category(y);
    return datamunge_plot_splom_mosaic(plot,&a,&b,spec->n_rows);
  }
  const datamunge_plot_SplomCategory c = category(x->categorical ? x : y);
  const datamunge_plot_SplomDistribution numeric = distribution(spec,x->categorical ? y : x);
  datamunge_plot_RGB* colors;
  DATAMUNGE_TRY(fills(spec,&c,&colors));
  const datamunge_status status = datamunge_plot_splom_raincloud(plot,&c,&numeric,colors,x->categorical);
  datamunge_free(colors);
  return status;
}

datamunge_status datamunge_plot_splom_panel(const datamunge_plot_SplomSpec* spec, size_t row, size_t col,
    datamunge_plot_PlotBuilder* plot) {
  if (spec && (row >= spec->n_columns || col >= spec->n_columns))
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Splom::panel: index out of range");
  DATAMUNGE_TRY(validate(spec));
  Geometry geo;
  DATAMUNGE_TRY(geometry(spec,&geo));
  return draw(plot,spec,row,col,geo);
}

datamunge_status datamunge_plot_splom_panels(const datamunge_plot_SplomSpec* spec,
    datamunge_plot_SplomBegin begin, datamunge_plot_SplomFinish finish, void* user) {
  DATAMUNGE_TRY(validate(spec));
  if (!begin || !finish)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom: missing panel callbacks");
  if (spec->n_columns > SIZE_MAX / spec->n_columns) return too_large();
  Geometry geo;
  DATAMUNGE_TRY(geometry(spec,&geo));
  for (size_t row = 0; row < spec->n_columns; ++row) {
    for (size_t col = 0; col < spec->n_columns; ++col) {
      datamunge_plot_PlotBuilder plot = {0};
      DATAMUNGE_TRY(begin(row,col,user,&plot));
      DATAMUNGE_TRY(draw(&plot,spec,row,col,geo));
      DATAMUNGE_TRY(finish(user));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Holds the native panels and their borrowed views until rendering finishes. */
typedef struct Grid {
  datamunge_plot_RPlot** owners;        /**< Owning C cells. */
  datamunge_plot_PlotView* plots;       /**< One view structure for each C cell. */
  const datamunge_plot_PlotView** views; /**< Row-major layout references into plots. */
  size_t count;                        /**< Number of owners created so far. */
} Grid;

/** @brief Starts a cell in a native-owned grid. */
static datamunge_status begin_cell(size_t row, size_t col, void* user, datamunge_plot_PlotBuilder* plot) {
  (void)row;
  (void)col;
  Grid* grid = user;
  DATAMUNGE_TRY(datamunge_plot_RPlot_create(grid->owners + grid->count));
  *plot = datamunge_plot_RPlot_builder(grid->owners[grid->count++]);
  return DATAMUNGE_OK;
}

/** @brief Retains the finished panel's view in row-major order. */
static datamunge_status finish_cell(void* user) {
  Grid* grid = user;
  const size_t i = grid->count - 1;
  datamunge_plot_RPlot_view(grid->owners[i],grid->plots + i);
  grid->views[i] = grid->plots + i;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_splom_render(const datamunge_plot_SplomSpec* spec,
    datamunge_plot_RenderFormat format, datamunge_plot_Rendered* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom: missing render output");
  *out = (datamunge_plot_Rendered){0};
  DATAMUNGE_TRY(validate(spec));
  const size_t n = spec->n_columns;
  if (n > SIZE_MAX / n) return too_large();
  const size_t cells = n * n;
  if (cells > SIZE_MAX / sizeof(datamunge_plot_PlotView) || cells > SIZE_MAX / sizeof(datamunge_plot_RPlot*) ||
      cells > SIZE_MAX / sizeof(datamunge_plot_PlotView*))
    return too_large();
  Grid grid = {datamunge_alloc(cells * sizeof(*grid.owners)), datamunge_alloc(cells * sizeof(*grid.plots)),
      datamunge_alloc(cells * sizeof(*grid.views)), 0};
  datamunge_status status = grid.owners && grid.plots && grid.views ?
      datamunge_plot_splom_panels(spec, begin_cell, finish_cell, &grid) : no_memory();
  if (status == DATAMUNGE_OK) {
    const datamunge_plot_LayoutView layout = {n,n,spec->width,spec->height,spec->dpi,spec->title,grid.views,grid.count,NULL};
    status = datamunge_plot_render_layout(&layout,format,out);
  }
  for (size_t i = 0; i < grid.count; ++i) datamunge_plot_RPlot_free(grid.owners[i]);
  datamunge_free(grid.owners);
  datamunge_free(grid.plots);
  datamunge_free(grid.views);
  return status;
}

/** @brief Compares label bytes exactly, including embedded zeros and non-ASCII bytes. */
static int compare_text(datamunge_text a, datamunge_text b) {
  const size_t shared = a.size < b.size ? a.size : b.size;
  const int cmp = shared ? memcmp(a.data,b.data,shared) : 0;
  return cmp ? cmp : (a.size > b.size) - (a.size < b.size);
}

/** @brief Adapts bytewise text comparison to qsort. */
static int compare_level(const void* a, const void* b) {
  return compare_text(*(const datamunge_text*)a, *(const datamunge_text*)b);
}

/** @brief Default maximum cardinality of text variables selected into the matrix. */
enum {
  default_levels = 12 /**< Include text columns with at most twelve observed labels. */
};

/** @brief Tests the input mask and the optional empty-label rule. */
static bool missing(const datamunge_dstruct_ColumnView* c, size_t row, bool omit_empty) {
  return (c->valid && !c->valid[row]) || (omit_empty && !c->strings[row].size);
}

/** @brief Collects small sets of labels without sorting the full row sequence. */
static datamunge_status discover(const datamunge_dstruct_ColumnView* column, bool omit_empty,
    datamunge_text levels[default_levels], size_t* count) {
  *count = 0;
  for (size_t row = 0; row < column->size; ++row) {
    if (missing(column,row,omit_empty)) continue;
    const datamunge_text value = column->strings[row];
    if (value.size && !value.data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom: missing label bytes");
    size_t i = 0;
    while (i < *count && compare_text(value,levels[i])) ++i;
    if (i < *count) continue;
    if (*count == default_levels) {
      ++*count;
      break;
    }
    levels[(*count)++] = value;
  }
  return DATAMUNGE_OK;
}

/** @brief Validates array shape before accessing a named source column. */
static datamunge_status validate_source(const datamunge_dstruct_ColumnView* column, size_t rows) {
  if (!column || column->size != rows ||
      (rows && (column->is_string ? !column->strings : !column->numbers)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom: missing or misaligned column values");
  return DATAMUNGE_OK;
}

void datamunge_plot_splom_encoding_clear(datamunge_plot_SplomEncoding* encoding) {
  if (!encoding) return;
  datamunge_free(encoding->codes);
  datamunge_free(encoding->levels);
  *encoding = (datamunge_plot_SplomEncoding){0};
}

/** @brief One representative of a dataframe group before lexicographic relabeling. */
typedef struct LabelKey {
  datamunge_text label; /**< Representative text. */
  size_t group;         /**< First-appearance group ID. */
} LabelKey;

/** @brief Sorts only distinct labels of a high-cardinality column. */
static int compare_key(const void* a, const void* b) {
  return compare_text(((const LabelKey*)a)->label,((const LabelKey*)b)->label);
}

/** @brief Relabels dataframe's first-appearance groups in lexicographic order. */
static datamunge_status relabel(const datamunge_dstruct_ColumnView* column, bool omit_empty,
    const size_t* groups, size_t n_groups, datamunge_plot_SplomEncoding* out) {
  if (n_groups > SIZE_MAX / sizeof(LabelKey) || n_groups > (size_t)INT_MAX + 1) return too_large();
  size_t* mapping = datamunge_alloc(n_groups * sizeof(*mapping));
  LabelKey* keys = datamunge_alloc(n_groups * sizeof(*keys));
  out->levels = datamunge_alloc(n_groups * sizeof(*out->levels));
  if (!mapping || !keys || !out->levels) {
    datamunge_free(mapping);
    datamunge_free(keys);
    return no_memory();
  }
  for (size_t i = 0; i < n_groups; ++i) mapping[i] = SIZE_MAX;
  size_t count = 0;
  for (size_t i = 0; i < column->size; ++i) {
    const size_t group = groups[i];
    if (mapping[group] != SIZE_MAX || missing(column,i,omit_empty)) continue;
    mapping[group] = count;
    keys[count++] = (LabelKey){column->strings[i],group};
  }
  qsort(keys,count,sizeof(*keys),compare_key);
  for (size_t i = 0; i < count; ++i) {
    mapping[keys[i].group] = i;
    out->levels[i] = keys[i].label;
  }
  for (size_t i = 0; i < column->size; ++i) {
    const size_t index = mapping[groups[i]];
    out->codes[i] = index == SIZE_MAX ? -1 : (int)index;
  }
  out->n_levels = count;
  datamunge_free(mapping);
  datamunge_free(keys);
  return DATAMUNGE_OK;
}

/** @brief Uses dataframe's hash grouping to deduplicate before sorting a large domain. */
static datamunge_status encode_large(const datamunge_dstruct_ColumnView* column, bool omit_empty,
    datamunge_plot_SplomEncoding* out) {
  const size_t n = column->size;
  if (n > SIZE_MAX / (4 * sizeof(size_t))) return too_large();
  for (size_t i = 0; i < n; ++i) {
    if (!missing(column,i,omit_empty) && column->strings[i].size && !column->strings[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom: missing label bytes");
  }
  size_t* row_groups = datamunge_alloc(n * sizeof(*row_groups));
  if (!row_groups) return no_memory();
  size_t groups;
  datamunge_status status = datamunge_dstruct_frame_group(column,1,n,row_groups,&groups);
  if (status == DATAMUNGE_OK) status = relabel(column,omit_empty,row_groups,groups,out);
  datamunge_free(row_groups);
  return status;
}

/** @brief Encodes a discovered set of zero to twelve labels. */
static datamunge_status encode_small(const datamunge_dstruct_ColumnView* column, bool omit_empty,
    datamunge_text* levels, size_t count, datamunge_plot_SplomEncoding* out) {
  if (count) {
    qsort(levels,count,sizeof(*levels),compare_level);
    out->levels = datamunge_alloc(count * sizeof(*out->levels));
    if (!out->levels) return no_memory();
    memcpy(out->levels,levels,count * sizeof(*levels));
    out->n_levels = count;
  }
  for (size_t i = 0; i < column->size; ++i) {
    if (missing(column,i,omit_empty)) {
      out->codes[i] = -1;
      continue;
    }
    size_t lo = 0, hi = count;
    while (lo + 1 < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (compare_text(levels[mid],column->strings[i]) <= 0) lo = mid;
      else hi = mid;
    }
    out->codes[i] = (int)lo;
  }
  return DATAMUNGE_OK;
}

/** @brief Limits for a moderate-cardinality index that uses no heap scratch. */
enum {
  local_levels = 256, /**< Distinct labels that the local index can store. */
  local_slots = 512   /**< Open-addressed index slots, always at most half full. */
};

/** @brief Chooses a bucket from the label length and its first and last bytes. */
static size_t label_bucket(datamunge_text label) {
  uint64_t prefix = 0, suffix = 0;
  const size_t width = label.size < sizeof(prefix) ? label.size : sizeof(prefix);
  if (width) memcpy(&prefix,label.data,width);
  if (label.size > sizeof(prefix)) memcpy(&suffix,label.data+label.size-sizeof(suffix),sizeof(suffix));
  uint64_t hash = (prefix ^ (suffix << 17) ^ (suffix >> 47) ^ (uint64_t)label.size);
  hash ^= hash >> 27;
  hash *= UINT64_C(0x9e3779b97f4a7c15);
  return (size_t)(hash >> 55);
}

/** @brief Encodes moderate domains using a bounded local index before falling back to dataframe grouping. */
static datamunge_status encode_local(const datamunge_dstruct_ColumnView* column, bool omit_empty,
    datamunge_plot_SplomEncoding* out) {
  LabelKey keys[local_levels];
  uint16_t index[local_slots] = {0};
  size_t count = 0;
  for (size_t row = 0; row < column->size; ++row) {
    if (missing(column,row,omit_empty)) {
      out->codes[row] = -1;
      continue;
    }
    const datamunge_text label = column->strings[row];
    if (label.size && !label.data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom: missing label bytes");
    size_t slot = label_bucket(label);
    while (index[slot] && compare_text(label,keys[index[slot]-1].label))
      slot = (slot + 1) & (local_slots - 1);
    if (!index[slot]) {
      if (count == local_levels) return encode_large(column,omit_empty,out);
      keys[count] = (LabelKey){label,count};
      index[slot] = (uint16_t)++count;
    }
    out->codes[row] = (int)index[slot] - 1;
  }

  out->levels = datamunge_alloc(count * sizeof(*out->levels));
  if (!out->levels) return no_memory();
  qsort(keys,count,sizeof(*keys),compare_key);
  int rank[local_levels];
  for (size_t i = 0; i < count; ++i) {
    out->levels[i] = keys[i].label;
    rank[keys[i].group] = (int)i;
  }
  for (size_t i = 0; i < column->size; ++i)
    if (out->codes[i] >= 0) out->codes[i] = rank[out->codes[i]];
  out->n_levels = count;
  return DATAMUNGE_OK;
}

/** @brief Allocates row codes and runs the appropriate encoding for a discovered domain. */
static datamunge_status encode(const datamunge_dstruct_ColumnView* column, bool omit_empty,
    datamunge_text* levels, size_t count, datamunge_plot_SplomEncoding* out) {
  const size_t n = column->size;
  if (!n) return DATAMUNGE_OK;
  if (n > SIZE_MAX / sizeof(int)) return too_large();
  out->codes = datamunge_alloc(n * sizeof(*out->codes));
  if (!out->codes) return no_memory();
  const datamunge_status status = count <= default_levels ? encode_small(column,omit_empty,levels,count,out)
                                                         : encode_local(column,omit_empty,out);
  if (status != DATAMUNGE_OK) datamunge_plot_splom_encoding_clear(out);
  return status;
}

datamunge_status datamunge_plot_splom_encode(const datamunge_dstruct_ColumnView* column,
    bool omit_empty, datamunge_plot_SplomEncoding* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom: missing encoding output");
  *out = (datamunge_plot_SplomEncoding){0};
  if (!column || !column->is_string)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom: encoding requires a text column");
  DATAMUNGE_TRY(validate_source(column,column->size));
  datamunge_text levels[default_levels];
  size_t count;
  DATAMUNGE_TRY(discover(column,omit_empty,levels,&count));
  return encode(column,omit_empty,levels,count,out);
}

/** @brief Looks up an input column by its full byte string, optionally requiring text. */
static const datamunge_plot_SplomSourceColumn* find_source(
    const datamunge_plot_SplomSourceColumn* source, size_t count, datamunge_text name, bool text_only) {
  for (size_t i = 0; i < count; ++i) {
    if (text_only && !source[i].values.is_string) continue;
    const datamunge_text key = source[i].name;
    if (key.size && !key.data) continue;
    if (!compare_text(key,name)) return source + i;
  }
  return NULL;
}

datamunge_status datamunge_plot_splom_group(const datamunge_plot_SplomSourceColumn* source,
    size_t n_source, datamunge_text name, datamunge_plot_SplomEncoding* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom: missing encoding output");
  *out = (datamunge_plot_SplomEncoding){0};
  if (!name.size) return DATAMUNGE_OK;
  if (!name.data || (n_source && !source))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom: missing grouping column or name");
  const datamunge_plot_SplomSourceColumn* column = find_source(source,n_source,name,true);
  if (!column) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
      "Splom::group_by: %.*s is not a string column of the data",
      name.size > INT_MAX ? INT_MAX : (int)name.size,name.data);
  return datamunge_plot_splom_encode(&column->values,true,out);
}

void datamunge_plot_splom_data_clear(datamunge_plot_SplomData* data) {
  if (!data) return;
  for (size_t i = 0; i < data->n_columns; ++i) {
    datamunge_plot_SplomColumn* c = data->columns + i;
    datamunge_free((void*)c->values);
    datamunge_free((void*)c->codes);
    datamunge_free((void*)c->levels);
  }
  datamunge_free(data->columns);
  *data = (datamunge_plot_SplomData){0};
}

/** @brief Adds one column with all numeric nulls represented by NaN. */
static datamunge_status add_source(datamunge_plot_SplomData* out, const datamunge_plot_SplomSourceColumn* source,
    bool automatic) {
  const datamunge_dstruct_ColumnView* c = &source->values;
  DATAMUNGE_TRY(validate_source(c,out->n_rows));
  if (source->name.size && !source->name.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom: missing column name");
  datamunge_plot_SplomColumn selected = {0};
  selected.name = source->name;
  selected.categorical = c->is_string != 0;
  if (selected.categorical) {
    datamunge_text levels[default_levels];
    size_t count;
    DATAMUNGE_TRY(discover(c,false,levels,&count));
    if (automatic && (!count || count > default_levels)) return DATAMUNGE_OK;
    datamunge_plot_SplomEncoding encoded = {0};
    DATAMUNGE_TRY(encode(c,false,levels,count,&encoded));
    selected.codes = encoded.codes;
    selected.levels = encoded.levels;
    selected.n_levels = encoded.n_levels;
  } else if (out->n_rows) {
    if (out->n_rows > SIZE_MAX / sizeof(double)) return too_large();
    double* values = datamunge_alloc(out->n_rows * sizeof(*values));
    if (!values) return no_memory();
    if (!c->valid) memcpy(values,c->numbers,out->n_rows * sizeof(*values));
    else for (size_t i = 0; i < out->n_rows; ++i) values[i] = c->valid[i] ? c->numbers[i] : NAN;
    selected.values = values;
  }
  out->columns[out->n_columns++] = selected;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_splom_prepare(const datamunge_plot_SplomSourceColumn* source,
    size_t n_source, size_t rows, const datamunge_text* requested, size_t n_requested, datamunge_plot_SplomData* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom: missing data output");
  *out = (datamunge_plot_SplomData){0};
  if ((n_source && !source) || (n_requested && !requested))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom: missing column views or requests");
  const size_t capacity = n_requested ? n_requested : n_source;
  if (capacity > SIZE_MAX / sizeof(*out->columns)) return too_large();
  datamunge_plot_SplomData data = {0};
  data.n_rows = rows;
  if (capacity) {
    data.columns = datamunge_alloc(capacity * sizeof(*data.columns));
    if (!data.columns) return no_memory();
  }
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < capacity && status == DATAMUNGE_OK; ++i) {
    if (!n_requested) {
      status = add_source(&data,source+i,true);
      continue;
    }
    const datamunge_text name = requested[i];
    const datamunge_plot_SplomSourceColumn* found = name.size && !name.data ? NULL :
        find_source(source,n_source,name,false);
    if (found) status = add_source(&data,found,false);
    else status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom::create: unknown column %.*s",
        name.size > INT_MAX ? INT_MAX : (int)name.size,name.data ? name.data : "");
  }
  if (status == DATAMUNGE_OK && data.n_columns < 2)
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom::create: a pairs plot needs at least two columns");
  if (status != DATAMUNGE_OK) datamunge_plot_splom_data_clear(&data);
  else *out = data;
  return status;
}

datamunge_status datamunge_plot_splom_check_options(const datamunge_plot_SplomSpec* spec) {
  if (!spec) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom: missing options");
  if (!spec->width || !spec->height)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom::size: width and height must be positive");
  if (!(isfinite(spec->dpi) && spec->dpi > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"dpi: resolution must be finite and positive");
  if (!(spec->marker_size > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom::marker_size: size must be positive");
  if (!spec->bins)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom::bins: bin count must be positive");
  if (!(spec->span > 0 && spec->span <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom::span: span must be in (0, 1]");
  if (!(spec->prediction_level > 0 && spec->prediction_level < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom::prediction_level: level must be in (0, 1)");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_splom_factor_colors(size_t rows, const int* factor, size_t n_factor,
    const datamunge_plot_RGB* palette, size_t n_colors, datamunge_plot_RGB fallback, datamunge_plot_RGB** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom: missing factor color output");
  *out = NULL;
  if (n_factor != rows || (rows && !factor))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom::color_by_factor: factor needs one code per data row");
  if (!palette || !n_colors)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,"Splom::color_by_factor: palette must not be empty");
  if (!rows) return DATAMUNGE_OK;
  if (rows > SIZE_MAX / sizeof(**out)) return too_large();
  datamunge_plot_RGB* colors = datamunge_alloc(rows * sizeof(*colors));
  if (!colors) return no_memory();
  for (size_t i = 0; i < rows; ++i) colors[i] = factor[i] > 0 ? palette[(size_t)(factor[i]-1) % n_colors] : fallback;
  *out = colors;
  return DATAMUNGE_OK;
}
