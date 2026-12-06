/** @file splom_categorical.c
 *  @brief Native stacked category bars and mosaic geometry.
 */
#include <datamunge/plot/splom_categorical.h>

#include <datamunge/base/alloc.h>
#include <datamunge/stats/chi_squared_test.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

/** @brief Ink for category labels and outlines. */
static const datamunge_plot_RGB ink = {31,41,55,1};

/** @brief Annotation and heading color. */
static const datamunge_plot_RGB heading = {55,65,81,1};

/** @brief Neutral mosaic color used when residuals are small or the test is unavailable. */
static const datamunge_plot_RGB neutral = {226,228,232,1};

/** @brief Reports that a categorical panel has no complete observations. */
static datamunge_status empty_category(datamunge_text name) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::panel: column %.*s has no values",
      name.size > INT_MAX ? INT_MAX : (int)name.size, name.data ? name.data : "");
}

/** @brief Reports a categorical panel allocation failure. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate Splom categories");
}

/** @brief Reports an unrepresentable category count or table. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Splom::panel: too many categories");
}

/** @brief Validates level IDs before using them as array indices. */
static datamunge_status validate(const datamunge_plot_SplomCategory* category, size_t count) {
  if (!category || (count && !category->codes) || (category->n_levels && !category->levels))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::panel: missing category codes or labels");
  for (size_t i = 0; i < count; ++i)
    if (category->codes[i] >= 0 && (size_t)category->codes[i] >= category->n_levels)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::panel: category index out of range");
  return DATAMUNGE_OK;
}

/** @brief Fits a byte prefix of a tick label into the estimated pixel width. */
static datamunge_text fit_label(datamunge_text label, double pixels) {
  const double bytes = pixels / 5.0;
  if (bytes <= 1 && label.size > 1) label.size = 1;
  else if (bytes > 1 && bytes < (double)label.size) label.size = (size_t)bytes;
  return label;
}

/** @brief Truncates a tick label to at most ten source bytes. */
static datamunge_text fit_vertical(datamunge_text label) {
  if (label.size > 10) label.size = 10;
  return label;
}

/** @brief Draws the filled categorical rectangle using its original corner order. */
static datamunge_status rectangle(datamunge_plot_PlotBuilder* plot, double x0, double x1, double y0, double y1,
    datamunge_plot_RGB color, bool filled) {
  const double x[] = {x0,x1,x1,x0}, y[] = {y0,y0,y1,y1};
  return datamunge_plot_polygon(plot, x, 4, y, 4, color, filled);
}

/** @brief Writes grid-free limits shared by both categorical panel types. */
static datamunge_status limits(datamunge_plot_PlotBuilder* plot, double x0, double x1, double height) {
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  settings->show_grid = false;
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, x0, x1));
  return datamunge_plot_PlotSettings_set_y_limits(settings, 0, height);
}

/** @brief Paints a categorical diagonal using the two layer passes from the C++ plot. */
static datamunge_status stacked_bar(datamunge_plot_PlotBuilder* plot, const datamunge_plot_SplomCategory* column,
    const datamunge_plot_RGB* colors, const double* counts, double total) {
  const datamunge_plot_PlotSettings* s = datamunge_plot_settings(plot);
  const double plot_w = (double)s->width - s->margin_left - s->margin_right;
  const double plot_h = (double)s->height - s->margin_top - s->margin_bottom;
  const double half = .35;
  double cumulative = 0;
  for (size_t i = 0; i < column->n_levels; ++i) {
    if (!counts[i]) continue;
    DATAMUNGE_TRY(rectangle(plot, -half, half, cumulative, cumulative + counts[i], colors[i], true));
    cumulative += counts[i];
  }
  DATAMUNGE_TRY(rectangle(plot, -half, half, 0, total, ink, false));
  cumulative = 0;
  for (size_t i = 0; i < column->n_levels; ++i) {
    if (!counts[i]) continue;
    if (counts[i] / (1.3 * total) * plot_h >= 11.0) {
      const datamunge_text label = fit_label(column->levels[i], plot_w * (2.0 * half) / 1.2 - 4.0);
      DATAMUNGE_TRY(datamunge_plot_text(plot, 0, cumulative + counts[i] * .5, label, ink, 9, .5));
    }
    cumulative += counts[i];
  }
  DATAMUNGE_TRY(limits(plot, -.6, .6, 1.3 * total));
  const double zero = 0;
  const datamunge_text empty = {0};
  DATAMUNGE_TRY(datamunge_plot_x_ticks(plot, &zero, 1, &empty, 1));
  return datamunge_plot_text(plot, 0, 1.15 * total, column->name, heading, 12, .5);
}

datamunge_status datamunge_plot_splom_category(datamunge_plot_PlotBuilder* plot,
    const datamunge_plot_SplomCategory* column, size_t count, const datamunge_plot_RGB* colors) {
  DATAMUNGE_TRY(validate(column, count));
  if (!plot || (column->n_levels && !colors))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::panel: missing plot or category colors");
  if (!column->n_levels) return empty_category(column->name);
  if (column->n_levels > SIZE_MAX / sizeof(double)) return too_large();
  double* counts = datamunge_calloc(column->n_levels, sizeof(*counts));
  if (!counts) return no_memory();
  double total = 0;
  for (size_t i = 0; i < count; ++i) {
    const int code = column->codes[i];
    if (code < 0) continue;
    counts[code] += 1.0;
    total += 1.0;
  }
  const datamunge_status status = total ? stacked_bar(plot,column,colors,counts,total) : empty_category(column->name);
  datamunge_free(counts);
  return status;
}

/** @brief Converts a Pearson residual to a fixed neutral-to-diverging tile shade. */
static datamunge_plot_RGB shade(double value) {
  if (value >= 4) return (datamunge_plot_RGB){33,102,172,1};
  if (value >= 2) return (datamunge_plot_RGB){146,197,222,1};
  if (value <= -4) return (datamunge_plot_RGB){178,24,43,1};
  if (value <= -2) return (datamunge_plot_RGB){244,165,130,1};
  return neutral;
}

/** @brief Marginal counts and nonempty original levels for one mosaic axis. */
typedef struct Margin {
  double* counts;   /**< Count per original level. */
  size_t* nonempty; /**< Original indices in axis order. */
  size_t size;      /**< Number of nonempty levels. */
} Margin;

/** @brief Tabulated counts and axis margins for one mosaic. */
typedef struct Mosaic {
  const double* table; /**< Cross-table with contiguous y indices. */
  size_t stride;       /**< Original number of y levels. */
  Margin x;             /**< Horizontal marginal groups. */
  Margin y;             /**< Vertical marginal groups. */
  double total;         /**< Number of complete rows. */
} Mosaic;

/** @brief Computes the Yates-corrected p-value after omitting empty margins. */
static datamunge_status independence(const Mosaic* m, double* out) {
  *out = NAN;
  if (m->x.size < 2 || m->y.size < 2) return DATAMUNGE_OK;
  const size_t n = m->x.size * m->y.size;
  double* flat = datamunge_alloc(n * sizeof(*flat));
  if (!flat) return no_memory();
  for (size_t i = 0; i < m->x.size; ++i)
    for (size_t j = 0; j < m->y.size; ++j) flat[i*m->y.size+j] = m->table[m->x.nonempty[i]*m->stride+m->y.nonempty[j]];
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  if (datamunge_stats_chi_squared_test_independence(flat,n,m->x.size,m->y.size,1,&result) == DATAMUNGE_OK)
    *out = result.p_value;
  datamunge_stats_HypothesisTestResult_clear(&result);
  datamunge_free(flat);
  return DATAMUNGE_OK;
}

/** @brief Draws one tile above its outline path in the same layer order as Splom. */
static datamunge_status tile(datamunge_plot_PlotBuilder* plot, double left, double right, double bottom,
    double top, datamunge_plot_RGB color) {
  DATAMUNGE_TRY(rectangle(plot,left,right,bottom,top,color,true));
  const double x[] = {left,right,right,left,left}, y[] = {bottom,bottom,top,top,bottom};
  return datamunge_plot_line(plot,x,5,y,5,(datamunge_text){0},ink,1);
}

/** @brief Coordinates and labels at the marginal centers along both displayed axes. */
typedef struct Ticks {
  double* at;              /**< Contiguous x ticks followed by y ticks. */
  datamunge_text* labels;  /**< Contiguous x labels followed by y labels. */
} Ticks;

/** @brief Emits the ordered rectangles and places ticks at marginal centers. */
static datamunge_status draw_tiles(datamunge_plot_PlotBuilder* plot, const Mosaic* m,
    const datamunge_plot_SplomCategory* x, const datamunge_plot_SplomCategory* y, double p_value, Ticks ticks) {
  const double gap = .02;
  const double x_space = 1.0 - gap * (double)(m->x.size - 1);
  const double y_space = 1.0 - gap * (double)(m->y.size - 1);
  const datamunge_plot_PlotSettings* s = datamunge_plot_settings(plot);
  const double plot_w = (double)s->width - s->margin_left - s->margin_right;
  double x0 = 0;
  for (size_t i = 0; i < m->x.size; ++i) {
    const size_t a = m->x.nonempty[i];
    const double width = x_space * m->x.counts[a] / m->total;
    double y0 = 0;
    for (size_t j = 0; j < m->y.size; ++j) {
      const size_t b = m->y.nonempty[j];
      const double count = m->table[a*m->stride+b], height = y_space * count / m->x.counts[a];
      const double expected = m->x.counts[a] * m->y.counts[b] / m->total;
      const double residual = (count - expected) / sqrt(expected);
      if (count > 0) DATAMUNGE_TRY(tile(plot,x0,x0+width,y0,y0+height,isnan(p_value) ? neutral : shade(residual)));
      y0 += height + gap;
    }
    ticks.at[i] = x0 + width * .5;
    ticks.labels[i] = fit_label(x->levels[a], width * plot_w - 2.0);
    x0 += width + gap;
  }
  double y0 = 0;
  for (size_t j = 0; j < m->y.size; ++j) {
    const size_t b = m->y.nonempty[j], at = m->x.size + j;
    const double height = y_space * m->y.counts[b] / m->total;
    ticks.at[at] = y0 + height * .5;
    ticks.labels[at] = fit_vertical(y->levels[b]);
    y0 += height + gap;
  }
  DATAMUNGE_TRY(limits(plot,0,1,1.14));
  DATAMUNGE_TRY(datamunge_plot_x_ticks(plot,ticks.at,m->x.size,ticks.labels,m->x.size));
  DATAMUNGE_TRY(datamunge_plot_y_ticks(plot,ticks.at+m->x.size,m->y.size,ticks.labels+m->x.size,m->y.size));
  char p_text[32];
  if (!isnan(p_value) && !(p_value < .001)) snprintf(p_text,sizeof(p_text),"chi2 p=%.3f",p_value);
  const char* caption = isnan(p_value) ? "chi2 n/a" : p_value < .001 ? "chi2 p<0.001" : p_text;
  return datamunge_plot_text(plot,.5,1.07,datamunge_text_of(caption),heading,9,.5);
}

/** @brief Counts complete cases and records positive margins in original level order. */
static void tabulate(const datamunge_plot_SplomCategory* x, const datamunge_plot_SplomCategory* y,
    size_t count, double* table, Mosaic* mosaic) {
  for (size_t i = 0; i < count; ++i) {
    if (x->codes[i] < 0 || y->codes[i] < 0) continue;
    table[(size_t)x->codes[i]*y->n_levels+(size_t)y->codes[i]] += 1.0;
    mosaic->total += 1.0;
  }
  for (size_t a = 0; a < x->n_levels; ++a) {
    for (size_t b = 0; b < y->n_levels; ++b) {
      const double value = table[a*y->n_levels+b];
      mosaic->x.counts[a] += value;
      mosaic->y.counts[b] += value;
    }
    if (mosaic->x.counts[a] > 0) mosaic->x.nonempty[mosaic->x.size++] = a;
  }
  for (size_t b = 0; b < y->n_levels; ++b)
    if (mosaic->y.counts[b] > 0) mosaic->y.nonempty[mosaic->y.size++] = b;
}

/** @brief Formats the same no-complete-cases error as the numeric panels. */
static datamunge_status no_pairs(datamunge_text x, datamunge_text y) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::panel: no complete rows for %.*s vs %.*s",
      x.size > INT_MAX ? INT_MAX : (int)x.size, x.data ? x.data : "",
      y.size > INT_MAX ? INT_MAX : (int)y.size, y.data ? y.data : "");
}

datamunge_status datamunge_plot_splom_mosaic(datamunge_plot_PlotBuilder* plot, const datamunge_plot_SplomCategory* x,
    const datamunge_plot_SplomCategory* y, size_t count) {
  DATAMUNGE_TRY(validate(x, count));
  DATAMUNGE_TRY(validate(y, count));
  if (!plot) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::panel: missing plot");
  const size_t a = x->n_levels, b = y->n_levels;
  if (!a || !b) return no_pairs(x->name, y->name);
  if (a > SIZE_MAX / sizeof(double) / b || a > SIZE_MAX - b) return too_large();
  const size_t margins = a + b;
  if (margins > SIZE_MAX / sizeof(double) || margins > SIZE_MAX / sizeof(size_t) ||
      margins > SIZE_MAX / sizeof(datamunge_text)) return too_large();
  double* table = datamunge_calloc(a * b, sizeof(*table));
  double* sums = datamunge_calloc(margins, sizeof(*sums));
  size_t* ids = datamunge_alloc(margins * sizeof(*ids));
  Ticks ticks = {datamunge_alloc(margins * sizeof(double)),datamunge_alloc(margins * sizeof(datamunge_text))};
  datamunge_status status;
  if (!table || !sums || !ids || !ticks.at || !ticks.labels) status = no_memory();
  else {
    Mosaic mosaic = {table,b,{sums,ids,0},{sums+a,ids+a,0},0};
    tabulate(x,y,count,table,&mosaic);
    if (!mosaic.total) status = no_pairs(x->name, y->name);
    else {
      double p_value;
      status = independence(&mosaic, &p_value);
      if (status == DATAMUNGE_OK) status = draw_tiles(plot,&mosaic,x,y,p_value,ticks);
    }
  }
  datamunge_free(ticks.labels);
  datamunge_free(ticks.at);
  datamunge_free(ids);
  datamunge_free(sums);
  datamunge_free(table);
  return status;
}
