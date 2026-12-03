/** @file ordered_dither.c
 *  @brief Bayer pixel comparisons with checked histories and exact-cell plots. */
#include <datamunge/algorithms/ordered_dither.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Element @p j of row view @p v. */
#define AT(v, j) ((v).data[(ptrdiff_t)(j) * (v).stride])

/** @brief Checked rows * cols. */
static datamunge_status cells(size_t rows, size_t cols, size_t* n) {
  if (cols && rows > SIZE_MAX / cols) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ordered dither: cell geometry");
  *n = rows * cols;
  return DATAMUNGE_OK;
}

/** @brief Validates a rectangular finite grid. */
static datamunge_status validate(const datamunge_cvec_f64* image, size_t rows, size_t* n) {
  const size_t cols = rows ? image[0].size : 0;
  for (size_t i = 0; i < rows; ++i) {
    if (image[i].size != cols)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ordered dither: rectangular grid required");
    for (size_t j = 0; j < cols; ++j)
      if (!isfinite(AT(image[i], j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ordered dither: finite intensities required");
  }
  return cells(rows, cols, n);
}

int datamunge_algorithms_bayer4_rank(size_t row, size_t col) {
  static const int ranks[4][4] = {{0, 8, 2, 10}, {12, 4, 14, 6}, {3, 11, 1, 9}, {15, 7, 13, 5}};
  return ranks[row % 4][col % 4];
}

double datamunge_algorithms_bayer4_threshold(size_t row, size_t col) {
  return (datamunge_algorithms_bayer4_rank(row, col) + .5) / 16. * 255.;
}

void datamunge_algorithms_OrderedDitherResult_free(datamunge_algorithms_OrderedDitherResult* r) {
  if (!r) return;
  datamunge_free(r->output);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_OrderedDitherTrace_free(datamunge_algorithms_OrderedDitherTrace* t) {
  if (!t) return;
  datamunge_algorithms_OrderedDitherResult_free(&t->result);
  datamunge_free(t->steps);
  memset(t, 0, sizeof *t);
}

/** @brief Shared producer; @p steps (n entries) is filled when non-NULL. */
static datamunge_status run(const datamunge_cvec_f64* image, size_t rows, size_t n,
                            datamunge_algorithms_OrderedDitherResult* out,
                            datamunge_algorithms_OrderedDitherPixel* steps) {
  const size_t cols = rows ? image[0].size : 0;
  datamunge_algorithms_OrderedDitherWork* w = &out->work;
  w->rows = rows;
  w->cols = cols;
  w->pixels = n;
  if (n) {
    if (n > SIZE_MAX / sizeof(int)) return DATAMUNGE_NO_MEMORY;
    out->output = (int*)datamunge_alloc(n * sizeof(int));
    if (!out->output) return DATAMUNGE_NO_MEMORY;
  }
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < cols; ++j) {
      datamunge_algorithms_OrderedDitherPixel s;
      s.row = i;
      s.col = j;
      s.rank = datamunge_algorithms_bayer4_rank(i, j);
      s.input = AT(image[i], j);
      s.threshold = datamunge_algorithms_bayer4_threshold(i, j);
      s.output = s.input > s.threshold ? 255 : 0;
      out->output[i * cols + j] = s.output;
      if (s.output)
        ++w->white;
      else
        ++w->black;
      w->input_sum += s.input;
      w->output_sum += s.output;
      if (!isfinite(w->input_sum) || !isfinite(w->output_sum))
        return datamunge_error(DATAMUNGE_OVERFLOW, "ordered dither: diagnostic sum");
      if (steps) steps[i * cols + j] = s;
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_ordered_dither_work(const datamunge_cvec_f64* image, size_t rows,
                                                          datamunge_algorithms_OrderedDitherResult* out) {
  memset(out, 0, sizeof *out);
  size_t n = 0;
  DATAMUNGE_TRY(validate(image, rows, &n));
  const datamunge_status st = run(image, rows, n, out, NULL);
  if (st != DATAMUNGE_OK) datamunge_algorithms_OrderedDitherResult_free(out);
  return st;
}

datamunge_status datamunge_algorithms_ordered_dither_trace(const datamunge_cvec_f64* image, size_t rows,
                                                           size_t max_entries,
                                                           datamunge_algorithms_OrderedDitherTrace* out) {
  memset(out, 0, sizeof *out);
  size_t n = 0;
  DATAMUNGE_TRY(validate(image, rows, &n));
  if (n > (SIZE_MAX - 2) / 3) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ordered dither: trace geometry");
  const size_t count = 2 + 3 * n;
  if (max_entries && count > max_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ordered dither: complete capture quota");
  if (n) {
    if (n > SIZE_MAX / sizeof *out->steps) return DATAMUNGE_NO_MEMORY;
    out->steps = (datamunge_algorithms_OrderedDitherPixel*)datamunge_alloc(n * sizeof *out->steps);
    if (!out->steps) return DATAMUNGE_NO_MEMORY;
  }
  out->step_count = n;
  out->captured_entries = count;
  const datamunge_status st = run(image, rows, n, &out->result, out->steps);
  if (st != DATAMUNGE_OK) datamunge_algorithms_OrderedDitherTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_ordered_dither_image_plot(datamunge_plot_PlotBuilder* p,
                                                                const datamunge_cvec_i32* image, size_t rows,
                                                                size_t max_pixels) {
  const size_t cols = rows ? image[0].size : 0;
  for (size_t i = 0; i < rows; ++i) {
    if (image[i].size != cols)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ordered dither plot: rectangular grid required");
    for (size_t j = 0; j < cols; ++j) {
      const int v = AT(image[i], j);
      if (v != 0 && v != 255)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ordered dither plot: binary0/255 required");
    }
  }
  size_t n = 0;
  DATAMUNGE_TRY(cells(rows, cols, &n));
  if ((max_pixels && n > max_pixels) || rows > 9007199254740991ULL || cols > 9007199254740991ULL)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ordered dither plot: complete cell/coordinate quota");
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("original column")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("negative original row")));
  if (!n) return DATAMUNGE_OK;
  const datamunge_plot_RGB white = {255, 255, 255, 255}, black = {0, 0, 0, 255};
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < cols; ++j) {
      const double x = (double)j, y = -(double)i;
      const double xs[4] = {x - .5, x + .5, x + .5, x - .5};
      const double ys[4] = {y - .5, y - .5, y + .5, y + .5};
      DATAMUNGE_TRY(datamunge_plot_polygon(p, xs, 4, ys, 4, AT(image[i], j) ? white : black, true));
    }
  datamunge_plot_PlotSettings* st = datamunge_plot_settings(p);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(st, -.5, (double)cols - .5));
  return datamunge_plot_PlotSettings_set_y_limits(st, -(double)rows + .5, .5);
}
