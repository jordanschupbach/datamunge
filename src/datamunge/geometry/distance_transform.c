/** @file distance_transform.c
 *  @brief Infinity-aware parabola envelopes, separable feature fields and bounded field graphics. */
#include <datamunge/geometry/distance_transform.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include "../base/text_impl.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/** @brief Largest element count of a C++ std::vector of std::vector (libstdc++: three pointers per
 *         element); the original checked its row count against this container limit. */
#define ROW_VECTOR_MAX ((size_t)(PTRDIFF_MAX / (3 * sizeof(void*))))
/** @brief Largest element count of a C++ std::vector<double>. */
#define DOUBLE_VECTOR_MAX ((size_t)(PTRDIFF_MAX / sizeof(double)))

/** @brief Checked counter addition. */
static datamunge_status add(size_t* a, size_t b) {
  if (b > SIZE_MAX - *a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "distance transform: count overflow");
  *a += b;
  return DATAMUNGE_OK;
}

/** @brief Checks rectangular cell arithmetic and an optional budget. */
static datamunge_status cells(size_t rows, size_t columns, size_t cap) {
  if (columns && rows > SIZE_MAX / columns)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "distance transform: cell count overflow");
  const size_t count = rows * columns;
  if (count > SIZE_MAX / 4 || (cap && count > cap) || rows > ROW_VECTOR_MAX || columns > DOUBLE_VECTOR_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "distance transform: complete shape/capacity limit");
  return DATAMUNGE_OK;
}

/** @brief Rejects NaN and negative infinity. */
static datamunge_status validate_costs(const double* f, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (isnan(f[i]) || f[i] == -INFINITY)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "distance transform: NaN/negative infinity cost");
  return DATAMUNGE_OK;
}

/** @brief Narrows a wide cost to a finite double. */
static datamunge_status narrow(long double value, double* out) {
  if (!(fabsl(value) <= (long double)DBL_MAX))
    return datamunge_error(DATAMUNGE_OVERFLOW, "distance transform: cost overflow");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/** @brief Scratch and optional capture of one line. */
typedef struct Line {
  size_t* envelope;                                   /**< Active sites (n). */
  long double* begin;                                 /**< Their left boundaries (n). */
  size_t active;                                      /**< Active count after the sweep. */
  datamunge_geometry_ParabolaComparison* comparisons; /**< Capture (2n) or NULL. */
  size_t n_comparisons;                               /**< Captured decisions. */
} Line;

/** @brief One envelope sweep and integer-query evaluation.
 *  Each counter is bounded by twice n. The caller allocated n long-double boundaries,
 *  so these per-line counters fit in size_t. Combining counters across lines is checked.
 */
static datamunge_status line(const double* f, size_t n, double* values, size_t* nearest, Line* s,
                             datamunge_geometry_DistanceTransformWork* w) {
  datamunge_geometry_DistanceTransformWork work = {.lines = 1, .input_values = n};
  size_t ne = 0;
  size_t n_comparisons = 0;
  const long double inf = INFINITY;
  for (size_t q = 0; q < n; ++q) {
    if (!isfinite(f[q])) continue;
    ++work.finite_candidates;
    long double crossing = -inf;
    while (ne) {
      const size_t p = s->envelope[ne - 1];
      const long double lp = (long double)p, lq = (long double)q;
      // Keep the widened subexpressions separate for TinyCC's x87 evaluation.
      const long double cost_q = f[q], cost_p = f[p];
      const long double half_q = cost_q / 2, half_p = cost_p / 2;
      const long double middle = (lp + lq) / 2, separation = lq - lp;
      const long double adjustment = (half_q - half_p) / separation;
      crossing = middle + adjustment;
      if (!(fabsl(crossing) <= LDBL_MAX))
        return datamunge_error(DATAMUNGE_OVERFLOW, "distance transform: nonfinite crossing");
      ++work.intersections;
      const bool remove = crossing <= s->begin[ne - 1];
      if (s->comparisons) {
        datamunge_geometry_ParabolaComparison* c = &s->comparisons[n_comparisons++];
        c->candidate = q;
        c->previous = p;
        c->intersection = crossing;
        c->previous_begin = s->begin[ne - 1];
        c->removed = remove;
      }
      if (!remove) break;
      --ne;
      ++work.envelope_pops;
    }
    s->envelope[ne] = q;
    s->begin[ne] = ne == 0 ? -inf : crossing;
    ++ne;
    if (work.max_envelope_size < ne) work.max_envelope_size = ne;
  }
  s->active = ne;
  s->n_comparisons = n_comparisons;
  work.envelope_pushes = work.finite_candidates;
  if (ne) {
    size_t selected = 0;
    for (size_t q = 0; q < n; ++q) {
      while (selected + 1 < ne && s->begin[selected + 1] < (long double)q)
        ++selected;
      const size_t p = s->envelope[selected];
      const long double delta = (long double)q - (long double)p;
      const long double distance = (long double)f[p] + delta * delta;
      DATAMUNGE_TRY(narrow(distance, &values[q]));
      if (nearest) nearest[q] = p;
    }
    work.selection_advances = selected;
    work.evaluations = n;
  } else {
    for (size_t q = 0; q < n; ++q) values[q] = INFINITY;
    if (nearest)
      for (size_t q = 0; q < n; ++q) nearest[q] = n;
  }
  *w = work;
  return DATAMUNGE_OK;
}

/** @brief Adds line counters into a total, keeping the largest envelope. */
static datamunge_status accumulate(datamunge_geometry_DistanceTransformWork* t,
                                   const datamunge_geometry_DistanceTransformWork* w) {
  DATAMUNGE_TRY(add(&t->lines, w->lines));
  DATAMUNGE_TRY(add(&t->input_values, w->input_values));
  DATAMUNGE_TRY(add(&t->finite_candidates, w->finite_candidates));
  DATAMUNGE_TRY(add(&t->intersections, w->intersections));
  DATAMUNGE_TRY(add(&t->envelope_pushes, w->envelope_pushes));
  DATAMUNGE_TRY(add(&t->envelope_pops, w->envelope_pops));
  DATAMUNGE_TRY(add(&t->selection_advances, w->selection_advances));
  DATAMUNGE_TRY(add(&t->evaluations, w->evaluations));
  if (t->max_envelope_size < w->max_envelope_size) t->max_envelope_size = w->max_envelope_size;
  return DATAMUNGE_OK;
}

/** @brief Allocates @p n elements of @p size bytes (one byte when n is zero). */
static void* alloc_n(size_t n, size_t size) {
  if (n > SIZE_MAX / size) return NULL;
  return datamunge_alloc(n ? n * size : 1);
}

datamunge_status datamunge_geometry_squared_distance_transform_1d(const double* f, size_t n, double* out) {
  DATAMUNGE_TRY(validate_costs(f, n));
  Line s = {NULL, NULL, 0, NULL, 0};
  s.envelope = (size_t*)alloc_n(n, sizeof(size_t));
  s.begin = (long double*)alloc_n(n, sizeof(long double));
  datamunge_geometry_DistanceTransformWork w;
  datamunge_status st = DATAMUNGE_NO_MEMORY;
  if (s.envelope && s.begin) st = line(f, n, out, NULL, &s, &w);
  datamunge_free(s.envelope);
  datamunge_free(s.begin);
  return st;
}

void datamunge_geometry_SquaredDistanceTrace_free(datamunge_geometry_SquaredDistanceTrace* t) {
  if (!t) return;
  datamunge_free(t->values);
  datamunge_free(t->nearest_index);
  datamunge_free(t->envelope_sites);
  datamunge_free(t->breakpoints);
  datamunge_free(t->comparisons);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_geometry_squared_distance_transform_1d_trace(const double* f, size_t n,
                                                                        size_t max_samples,
                                                                        datamunge_geometry_SquaredDistanceTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate_costs(f, n));
  if (max_samples && n > max_samples) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "distance transform: sample cap");
  out->n = n;
  out->values = (double*)alloc_n(n, sizeof(double));
  out->nearest_index = (size_t*)alloc_n(n, sizeof(size_t));
  out->envelope_sites = (size_t*)alloc_n(n, sizeof(size_t));
  out->breakpoints = (long double*)alloc_n(n + 1, sizeof(long double));
  out->comparisons = n <= SIZE_MAX / 2 ? (datamunge_geometry_ParabolaComparison*)alloc_n(
                                             2 * n, sizeof(datamunge_geometry_ParabolaComparison))
                                       : NULL;
  datamunge_status st = DATAMUNGE_NO_MEMORY;
  if (out->values && out->nearest_index && out->envelope_sites && out->breakpoints && out->comparisons) {
    Line s = {out->envelope_sites, out->breakpoints, 0, out->comparisons, 0};
    st = line(f, n, out->values, out->nearest_index, &s, &out->work);
    if (st == DATAMUNGE_OK) {
      out->n_comparisons = s.n_comparisons;
      if (s.active) {
        out->n_sites = s.active;
        out->breakpoints[s.active] = INFINITY;
        out->n_breakpoints = s.active + 1;
      }
    }
  }
  if (st != DATAMUNGE_OK) datamunge_geometry_SquaredDistanceTrace_free(out);
  return st;
}

void datamunge_geometry_DistanceTransformTrace_free(datamunge_geometry_DistanceTransformTrace* t) {
  if (!t) return;
  datamunge_free(t->distance);
  datamunge_free(t->squared_distance);
  datamunge_free(t->nearest_row);
  datamunge_free(t->nearest_column);
  datamunge_free(t->column_squared);
  datamunge_free(t->column_nearest_row);
  memset(t, 0, sizeof *t);
}

/** @brief Column then row passes over a validated grid (all outputs allocated). */
static datamunge_status grid_run(const datamunge_cvec_u8* grid, size_t rows, size_t columns, bool features,
                                 bool capture, size_t* column_rows, datamunge_geometry_DistanceTransformTrace* out) {
  const size_t count = rows * columns;
  for (size_t k = 0; k < count; ++k) out->distance[k] = out->squared_distance[k] = INFINITY;
  if (features)
    for (size_t k = 0; k < count; ++k) {
      column_rows[k] = out->nearest_row[k] = rows;
      out->nearest_column[k] = columns;
    }
  if (!rows || !columns) return DATAMUNGE_OK;
  const size_t longest = rows < columns ? columns : rows;
  double* f = (double*)alloc_n(2 * longest, sizeof(double));
  size_t* indices = (size_t*)alloc_n(features ? 2 * longest : longest, sizeof(size_t));
  long double* begin = (long double*)alloc_n(longest, sizeof(long double));
  datamunge_status st = DATAMUNGE_NO_MEMORY;
  if (f && indices && begin) {
    double* values = f + longest;
    size_t* nearest = features ? indices + longest : NULL;
    Line s = {indices, begin, 0, NULL, 0};
    datamunge_geometry_DistanceTransformWork w;
    st = DATAMUNGE_OK;
    for (size_t c = 0; c < columns && st == DATAMUNGE_OK; ++c) {
      for (size_t r = 0; r < rows; ++r) f[r] = grid[r].data[(ptrdiff_t)c * grid[r].stride] ? 0 : INFINITY;
      st = line(f, rows, values, nearest, &s, &w);
      if (st == DATAMUNGE_OK) st = accumulate(&out->work, &w);
      if (st != DATAMUNGE_OK) break;
      for (size_t r = 0; r < rows; ++r) {
        out->squared_distance[r * columns + c] = values[r];
        if (features) column_rows[r * columns + c] = nearest[r];
      }
    }
    if (st == DATAMUNGE_OK && capture) {
      memcpy(out->column_squared, out->squared_distance, count * sizeof(double));
      memcpy(out->column_nearest_row, column_rows, count * sizeof(size_t));
    }
    for (size_t r = 0; r < rows && st == DATAMUNGE_OK; ++r) {
      double* row = out->squared_distance + r * columns;
      st = line(row, columns, values, nearest, &s, &w);
      if (st == DATAMUNGE_OK) st = accumulate(&out->work, &w);
      if (st != DATAMUNGE_OK) break;
      memcpy(row, values, columns * sizeof(double));
      for (size_t c = 0; c < columns; ++c) {
        out->distance[r * columns + c] = sqrt(row[c]);
        if (features) {
          const size_t source = nearest[c];
          out->nearest_column[r * columns + c] = source;
          out->nearest_row[r * columns + c] = source < columns ? column_rows[r * columns + source] : rows;
        }
      }
    }
  }
  datamunge_free(f);
  datamunge_free(indices);
  datamunge_free(begin);
  return st;
}

datamunge_status datamunge_geometry_euclidean_distance_transform(const datamunge_cvec_u8* grid, size_t rows, int mode,
                                                                 size_t max_cells,
                                                                 datamunge_geometry_DistanceTransformTrace* out) {
  memset(out, 0, sizeof *out);
  const size_t columns = rows ? grid[0].size : 0;
  for (size_t r = 0; r < rows; ++r)
    if (grid[r].size != columns) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "distance transform: ragged grid");
  DATAMUNGE_TRY(cells(rows, columns, mode == DATAMUNGE_GEOMETRY_DT_TRACE ? max_cells : 0));
  const bool features = mode != DATAMUNGE_GEOMETRY_DT_DISTANCE, capture = mode == DATAMUNGE_GEOMETRY_DT_TRACE;
  const size_t count = rows * columns;
  out->rows = rows;
  out->columns = columns;
  out->distance = (double*)alloc_n(count, sizeof(double));
  out->squared_distance = (double*)alloc_n(count, sizeof(double));
  bool ok = out->distance && out->squared_distance;
  size_t* column_rows = NULL;
  if (features) {
    out->nearest_row = (size_t*)alloc_n(count, sizeof(size_t));
    out->nearest_column = (size_t*)alloc_n(count, sizeof(size_t));
    column_rows = (size_t*)alloc_n(count, sizeof(size_t));
    ok = ok && out->nearest_row && out->nearest_column && column_rows;
  }
  if (capture) {
    out->column_squared = (double*)alloc_n(count, sizeof(double));
    out->column_nearest_row = (size_t*)alloc_n(count, sizeof(size_t));
    ok = ok && out->column_squared && out->column_nearest_row;
  }
  datamunge_status st = ok ? grid_run(grid, rows, columns, features, capture, column_rows, out) : DATAMUNGE_NO_MEMORY;
  datamunge_free(column_rows);
  if (st != DATAMUNGE_OK) datamunge_geometry_DistanceTransformTrace_free(out);
  return st;
}

datamunge_status datamunge_geometry_distance_site_grid(size_t rows, size_t columns, const size_t* sites, size_t nsites,
                                                       size_t max_cells, uint8_t** out) {
  *out = NULL;
  for (size_t k = 0; k < nsites; ++k)
    if (sites[2 * k] >= rows || sites[2 * k + 1] >= columns)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "site grid: site outside shape");
  DATAMUNGE_TRY(cells(rows, columns, max_cells));
  const size_t count = rows * columns;
  if (count == 0) return DATAMUNGE_OK;
  uint8_t* g = (uint8_t*)datamunge_alloc(count);
  if (!g) return DATAMUNGE_NO_MEMORY;
  memset(g, 0, count);
  for (size_t k = 0; k < nsites; ++k) g[sites[2 * k] * columns + sites[2 * k + 1]] = 1;
  *out = g;
  return DATAMUNGE_OK;
}

/** @brief An opaque colour. */
static datamunge_plot_RGB rgb(int r, int g, int b) {
  datamunge_plot_RGB c = {r, g, b, 1.0};
  return c;
}

/** @brief Read a field cell at the signed column stride. */
static double distance_at(datamunge_cvec_f64 row, size_t column) {
  return row.data[(ptrdiff_t)column * row.stride];
}

/** @brief Append a distance using the selected formatter and handle buffer errors. */
static datamunge_status numeric_label(double value, int precision, bool fixed,
                                      datamunge_text_buffer* label,
                                      datamunge_geometry_DistanceLabelFormatter format, void* user) {
  if (label->failed)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "distance plot: label allocation");
  if (format) {
    DATAMUNGE_TRY(format(value, precision, fixed, label, user));
  } else {
    char text[64];
    const int length = snprintf(text, sizeof text, fixed ? "%.*f" : "%.*g", precision, value);
    if (length < 0 || (size_t)length >= sizeof text)
      return datamunge_error(DATAMUNGE_LOGIC_ERROR, "distance plot: cannot format label");
    const size_t size = datamunge_classic_radix(text, (size_t)length);
    datamunge_text_append(label, datamunge_text_n(text, size));
  }
  if (label->failed)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "distance plot: label allocation");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_plot_distance_field(datamunge_plot_PlotBuilder* p,
                                                        const datamunge_cvec_f64* d, size_t rows, bool annotate,
                                                        size_t max_cells) {
  return datamunge_geometry_plot_distance_field_with_formatter(p, d, rows, annotate, max_cells, NULL, NULL);
}

datamunge_status datamunge_geometry_plot_distance_field_with_formatter(
    datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* d, size_t rows, bool annotate,
    size_t max_cells, datamunge_geometry_DistanceLabelFormatter format, void* user) {
  const size_t columns = rows ? d[0].size : 0;
  if (!rows || !columns) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "distance plot: nonempty field required");
  for (size_t r = 0; r < rows; ++r)
    if (d[r].size != columns) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "distance plot: ragged field");
  DATAMUNGE_TRY(cells(rows, columns, max_cells));
  size_t nvalues = 0, nsites = 0;
  double maximum = 0;
  for (size_t r = 0; r < rows; ++r)
    for (size_t c = 0; c < columns; ++c) {
      const double v = distance_at(d[r], c);
      if (isnan(v) || v < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "distance plot: invalid distance");
      if (isfinite(v)) {
        if (nvalues == 0 || maximum < v) maximum = v;
        ++nvalues;
      }
      if (v == 0) ++nsites;
    }
  double* values = (double*)alloc_n(nvalues + 2 * nsites, sizeof(double));
  datamunge_plot_RGB* colors = (datamunge_plot_RGB*)alloc_n(nvalues, sizeof(datamunge_plot_RGB));
  double* ticks = (double*)alloc_n(rows, sizeof(double));
  datamunge_text* labels = (datamunge_text*)alloc_n(rows, sizeof(datamunge_text));
  char* label_chars = (char*)alloc_n(rows, 24);
  datamunge_text_buffer label = {0};
  datamunge_status st = DATAMUNGE_NO_MEMORY;
  if (values && colors && ticks && labels && label_chars) {
    double* site_x = values + nvalues;
    double* site_y = site_x + nsites;
    size_t iv = 0, is = 0;
    for (size_t r = 0; r < rows; ++r)
      for (size_t c = 0; c < columns; ++c) {
        const double v = distance_at(d[r], c);
        if (isfinite(v)) values[iv++] = v;
        if (v == 0) {
          site_x[is] = (double)c;
          site_y[is++] = -(double)r;
        }
      }
    const datamunge_plot_RGB palette[5] = {rgb(248, 250, 252), rgb(191, 219, 254), rgb(96, 165, 250),
                                           rgb(37, 99, 235), rgb(30, 58, 138)};
    st = nvalues ? datamunge_plot_value_colors(values, nvalues, palette, 5, 0, maximum ? maximum : 1, colors)
                 : DATAMUNGE_OK;
    size_t index = 0;
    for (size_t r = 0; r < rows && st == DATAMUNGE_OK; ++r)
      for (size_t c = 0; c < columns && st == DATAMUNGE_OK; ++c) {
        const double v = distance_at(d[r], c);
        const datamunge_plot_RGB color = isfinite(v) ? colors[index++] : rgb(220, 220, 220);
        const double x = (double)c, y = -(double)r;
        const double px[4] = {x - .5, x + .5, x + .5, x - .5}, py[4] = {y - .5, y - .5, y + .5, y + .5};
        st = datamunge_plot_polygon(p, px, 4, py, 4, color, true);
        if (st == DATAMUNGE_OK && annotate && isfinite(v) && v > 0) {
          label.size = 0;
          st = numeric_label(v, 1, v < 10000, &label, format, user);
          if (st == DATAMUNGE_OK)
            st = datamunge_plot_text(p, x, y, datamunge_text_n(label.data, label.size),
                                     v > maximum * .65 ? rgb(255, 255, 255) : rgb(17, 24, 39), 12, 0.5);
        }
      }
    if (st == DATAMUNGE_OK && nsites)
      st = datamunge_plot_points(p, site_x, nsites, site_y, nsites, datamunge_text_of(""), rgb(0, 0, 0), 4);
    const size_t stride = rows / 8 < 1 ? 1 : rows / 8;
    size_t nticks = 0;
    for (size_t r = 0; r < rows; r += stride) {
      ticks[nticks] = -(double)r;
      char* text = label_chars + 24 * nticks;
      const int len = datamunge_text_snprintf(text, 24, "%zu", r);
      labels[nticks] = datamunge_text_n(text, (size_t)len);
      ++nticks;
    }
    datamunge_plot_PlotSettings* s = datamunge_plot_settings(p);
    if (st == DATAMUNGE_OK)
      st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Distance field; black points are sites"));
    if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("column"));
    if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("row (downward)"));
    if (st == DATAMUNGE_OK) st = datamunge_plot_PlotSettings_set_x_limits(s, -.5, (double)columns - .5);
    if (st == DATAMUNGE_OK) st = datamunge_plot_PlotSettings_set_y_limits(s, -(double)rows + .5, 3);
    if (st == DATAMUNGE_OK) st = datamunge_plot_y_ticks(p, ticks, nticks, labels, nticks);
    if (st == DATAMUNGE_OK) {
      s->show_grid = false;
      if (nvalues == 0) {
        const datamunge_text l = datamunge_text_of("no site: infinity");
        const datamunge_plot_RGB grey = rgb(220, 220, 220);
        st = datamunge_plot_legend(p, &l, 1, &grey, 1);
      } else {
        label.size = 0;
        datamunge_text_append(&label, datamunge_text_of("distance "));
        st = numeric_label(maximum, 3, false, &label, format, user);
        if (st == DATAMUNGE_OK) {
          const datamunge_text l[3] = {
              datamunge_text_of("distance 0"), datamunge_text_n(label.data, label.size), datamunge_text_of("site")};
          const datamunge_plot_RGB cl[3] = {palette[0], palette[4], rgb(0, 0, 0)};
          st = datamunge_plot_legend(p, l, 3, cl, 3);
        }
      }
    }
  }
  datamunge_text_buffer_free(&label);
  datamunge_free(values);
  datamunge_free(colors);
  datamunge_free(ticks);
  datamunge_free(labels);
  datamunge_free(label_chars);
  return st;
}
