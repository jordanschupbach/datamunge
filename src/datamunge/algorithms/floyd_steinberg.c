/** @file floyd_steinberg.c
 *  @brief Shared validated raster quantization, actual updates and signed boundary accounting.
 */
#include <datamunge/algorithms/floyd_steinberg.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status fs_product(size_t a, size_t b, size_t* out) {
  if (b && a > SIZE_MAX / b) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "dither: product overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status fs_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "dither: entry sum overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status fs_accumulate(long double* sum, long double value) {
  *sum += value;
  if (!isfinite(*sum)) return datamunge_error(DATAMUNGE_OVERFLOW, "dither: nonfinite diagnostic");
  return DATAMUNGE_OK;
}

static datamunge_status fs_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "dither: out of memory"); }

static datamunge_status fs_prepare(const double* const* image, const size_t* widths, size_t rows,
                                   datamunge_algorithms_FloydSteinbergWork* w) {
  memset(w, 0, sizeof *w);
  w->rows = rows;
  w->cols = rows ? widths[0] : 0;
  for (size_t r = 0; r < rows; ++r)
    if (widths[r] != w->cols) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dither: ragged rows");
  DATAMUNGE_TRY(fs_product(w->rows, w->cols, &w->pixels));
  DATAMUNGE_TRY(fs_product(4, w->pixels, &w->neighbor_slots));
  for (size_t r = 0; r < rows; ++r)
    for (size_t c = 0; c < w->cols; ++c)
      if (!isfinite(image[r][c])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dither: nonfinite input");
  for (size_t r = 0; r < rows; ++r)
    for (size_t c = 0; c < w->cols; ++c) DATAMUNGE_TRY(fs_accumulate(&w->input_sum, (long double)image[r][c]));
  return DATAMUNGE_OK;
}

/** @brief Diffuses on the owned row-major scratch @p image into @p output; @p trace may be NULL. */
static datamunge_status fs_run(double* image, int* output, datamunge_algorithms_FloydSteinbergWork* w,
                               datamunge_algorithms_FloydSteinbergTrace* trace) {
  size_t update_cap = 0;
  const size_t cols = w->cols;
  for (size_t r = 0; r < w->rows; ++r)
    for (size_t c = 0; c < cols; ++c) {
      const double value = image[r * cols + c];
      const int q = value < DATAMUNGE_ALGORITHMS_FLOYD_STEINBERG_THRESHOLD ? 0 : 255;
      const double error = value - q;
      if (!isfinite(error)) return datamunge_error(DATAMUNGE_OVERFLOW, "dither: nonfinite quantization error");
      output[r * cols + c] = q;
      if (q) ++w->white;
      else ++w->black;
      DATAMUNGE_TRY(fs_accumulate(&w->output_sum, q));
      if (r == 0 && c == 0) w->working_min = w->working_max = value;
      else {
        w->working_min = value < w->working_min ? value : w->working_min;
        w->working_max = w->working_max < value ? value : w->working_max;
      }
      datamunge_algorithms_FloydSteinbergStep step;
      memset(&step, 0, sizeof step);
      step.row = r;
      step.col = c;
      step.value_before = value;
      step.quantized = q;
      step.error = error;
      step.update_begin = trace ? trace->update_count : 0;
      const datamunge_algorithms_FloydSteinbergStencil stencil =
          datamunge_algorithms_floyd_steinberg_stencil(w->rows, cols, r, c);
      for (size_t k = 0; k < 4; ++k) {
        const datamunge_algorithms_FloydSteinbergNeighbor* n = &stencil.candidates[k];
        if (!n->in_bounds) {
          ++w->discarded_slots;
          step.discarded_numerator += n->numerator;
          continue;
        }
        const double before = image[n->row * cols + n->col], transfer = error * (double)n->numerator / 16.0,
                     after = before + transfer;
        if (!isfinite(transfer) || !isfinite(after))
          return datamunge_error(DATAMUNGE_OVERFLOW, "dither: nonfinite diffusion update");
        image[n->row * cols + n->col] = after;
        ++w->updates;
        if (trace) {
          if (trace->update_count == update_cap) {
            const size_t next = update_cap ? update_cap * 2 : 64;
            datamunge_algorithms_FloydSteinbergUpdate* u = (datamunge_algorithms_FloydSteinbergUpdate*)datamunge_realloc(
                trace->updates, next * sizeof *u);
            if (!u) return fs_oom();
            trace->updates = u;
            update_cap = next;
          }
          datamunge_algorithms_FloydSteinbergUpdate* u = &trace->updates[trace->update_count++];
          u->direction = n->direction;
          u->row = n->row;
          u->col = n->col;
          u->value_before = before;
          u->transfer = transfer;
          u->value_after = after;
        }
      }
      step.boundary_loss = (long double)error * (long double)step.discarded_numerator / 16.L;
      DATAMUNGE_TRY(fs_accumulate(&w->boundary_loss, step.boundary_loss));
      if (trace) {
        step.update_end = trace->update_count;
        trace->steps[trace->step_count++] = step;
      }
    }
  w->balance_residual = w->input_sum - w->output_sum - w->boundary_loss;
  if (!isfinite(w->balance_residual))
    return datamunge_error(DATAMUNGE_OVERFLOW, "dither: nonfinite balance residual");
  return DATAMUNGE_OK;
}

/** @brief Row-major copy of validated rows. */
static double* fs_copy(const double* const* image, size_t rows, size_t cols) {
  const size_t n = rows * cols;
  double* out = (double*)datamunge_alloc(n ? n * sizeof *out : 1);
  if (!out) return NULL;
  for (size_t r = 0; r < rows; ++r)
    if (cols) memcpy(out + r * cols, image[r], cols * sizeof *out);
  return out;
}

void datamunge_algorithms_FloydSteinbergTrace_free(datamunge_algorithms_FloydSteinbergTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->input);
  datamunge_free(trace->output);
  datamunge_free(trace->steps);
  datamunge_free(trace->updates);
  memset(trace, 0, sizeof *trace);
}

datamunge_algorithms_FloydSteinbergStencil datamunge_algorithms_floyd_steinberg_stencil(size_t rows, size_t cols,
                                                                                        size_t row, size_t col) {
  datamunge_algorithms_FloydSteinbergStencil s;
  memset(&s, 0, sizeof s);
  if (row >= rows || col >= cols) return s;
  static const size_t numerators[4] = {7, 3, 5, 1};
  s.count = 4;
  for (size_t k = 0; k < 4; ++k) {
    s.candidates[k].direction = k;
    s.candidates[k].numerator = numerators[k];
  }
  if (col < cols - 1) {
    s.candidates[0].in_bounds = true;
    s.candidates[0].row = row;
    s.candidates[0].col = col + 1;
  }
  if (row < rows - 1) {
    if (col > 0) {
      s.candidates[1].in_bounds = true;
      s.candidates[1].row = row + 1;
      s.candidates[1].col = col - 1;
    }
    s.candidates[2].in_bounds = true;
    s.candidates[2].row = row + 1;
    s.candidates[2].col = col;
    if (col < cols - 1) {
      s.candidates[3].in_bounds = true;
      s.candidates[3].row = row + 1;
      s.candidates[3].col = col + 1;
    }
  }
  return s;
}

datamunge_status datamunge_algorithms_floyd_steinberg_work(const double* const* image, const size_t* widths,
                                                           size_t rows, int** output,
                                                           datamunge_algorithms_FloydSteinbergWork* work) {
  datamunge_algorithms_FloydSteinbergWork w;
  DATAMUNGE_TRY(fs_prepare(image, widths, rows, &w));
  double* scratch = fs_copy(image, w.rows, w.cols);
  int* out = (int*)datamunge_alloc(w.pixels ? w.pixels * sizeof *out : 1);
  if (!scratch || !out) {
    datamunge_free(scratch);
    datamunge_free(out);
    return fs_oom();
  }
  const datamunge_status st = fs_run(scratch, out, &w, NULL);
  datamunge_free(scratch);
  if (st != DATAMUNGE_OK) {
    datamunge_free(out);
    return st;
  }
  if (!w.pixels) {
    datamunge_free(out);
    out = NULL;
  }
  *output = out;
  *work = w;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_floyd_steinberg_trace(const double* const* image, const size_t* widths,
                                                            size_t rows, size_t cap,
                                                            datamunge_algorithms_FloydSteinbergTrace* out) {
  datamunge_algorithms_FloydSteinbergWork w;
  DATAMUNGE_TRY(fs_prepare(image, widths, rows, &w));
  size_t twice_rows = 0, seven = 0, bound = 0;
  DATAMUNGE_TRY(fs_product(2, w.rows, &twice_rows));
  DATAMUNGE_TRY(fs_product(7, w.pixels, &seven));
  DATAMUNGE_TRY(fs_add(twice_rows, seven, &bound));
  if ((cap && bound > cap) || w.pixels > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_FloydSteinbergStep) ||
      w.neighbor_slots > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_FloydSteinbergUpdate))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "dither: complete trace entry cap or container limit");
  datamunge_algorithms_FloydSteinbergTrace t;
  memset(&t, 0, sizeof t);
  t.work = w;
  t.input = fs_copy(image, w.rows, w.cols);
  double* scratch = fs_copy(image, w.rows, w.cols);
  t.output = (int*)datamunge_alloc(w.pixels ? w.pixels * sizeof(int) : 1);
  t.steps = (datamunge_algorithms_FloydSteinbergStep*)datamunge_alloc(
      w.pixels ? w.pixels * sizeof(datamunge_algorithms_FloydSteinbergStep) : 1);
  if (!t.input || !scratch || !t.output || !t.steps) {
    datamunge_free(scratch);
    datamunge_algorithms_FloydSteinbergTrace_free(&t);
    return fs_oom();
  }
  const datamunge_status st = fs_run(scratch, t.output, &t.work, &t);
  datamunge_free(scratch);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_FloydSteinbergTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_threshold_dither(const double* const* image, const size_t* widths, size_t rows,
                                                       int** output) {
  datamunge_algorithms_FloydSteinbergWork w;
  DATAMUNGE_TRY(fs_prepare(image, widths, rows, &w));
  if (!w.pixels) {
    *output = NULL;
    return DATAMUNGE_OK;
  }
  int* out = (int*)datamunge_alloc(w.pixels * sizeof *out);
  if (!out) return fs_oom();
  for (size_t r = 0; r < w.rows; ++r)
    for (size_t c = 0; c < w.cols; ++c)
      out[r * w.cols + c] = image[r][c] < DATAMUNGE_ALGORITHMS_FLOYD_STEINBERG_THRESHOLD ? 0 : 255;
  *output = out;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_dither_gradient(size_t rows, size_t cols, size_t cap, double** out) {
  if (!rows || !cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dither gradient: dimensions must be positive");
  size_t n = 0;
  DATAMUNGE_TRY(fs_product(rows, cols, &n));
  if (cap && n > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "dither gradient: complete pixel cap");
  if (n > (size_t)PTRDIFF_MAX / sizeof(double)) return fs_oom();
  double* g = (double*)datamunge_calloc(n, sizeof *g);
  if (!g) return fs_oom();
  if (cols > 1)
    for (size_t r = 0; r < rows; ++r)
      for (size_t c = 0; c < cols; ++c) g[r * cols + c] = 255.0 * (double)c / (double)(cols - 1);
  *out = g;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_dither_region_stats(const double* const* input, const size_t* input_widths,
                                                          size_t input_rows, const int* const* output,
                                                          const size_t* output_widths, size_t output_rows,
                                                          size_t first, size_t last,
                                                          datamunge_algorithms_DitherRegionStats* out) {
  datamunge_algorithms_FloydSteinbergWork w;
  DATAMUNGE_TRY(fs_prepare(input, input_widths, input_rows, &w));
  if (output_rows != w.rows) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dither stats: output shape mismatch");
  for (size_t r = 0; r < output_rows; ++r)
    if (output_widths[r] != w.cols)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dither stats: output shape mismatch");
  for (size_t r = 0; r < output_rows; ++r)
    for (size_t c = 0; c < w.cols; ++c)
      if (output[r][c] != 0 && output[r][c] != 255)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dither stats: nonbinary output");
  if (first > last || last > w.cols) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dither stats: invalid column range");
  datamunge_algorithms_DitherRegionStats s;
  memset(&s, 0, sizeof s);
  long double original = 0, quantized = 0;
  for (size_t r = 0; r < w.rows; ++r)
    for (size_t c = first; c < last; ++c) {
      ++s.pixels;
      if (output[r][c]) ++s.white;
      else ++s.black;
      DATAMUNGE_TRY(fs_accumulate(&original, input[r][c]));
      DATAMUNGE_TRY(fs_accumulate(&quantized, output[r][c]));
    }
  if (s.pixels) {
    s.input_mean = original / (long double)s.pixels;
    s.output_mean = quantized / (long double)s.pixels;
    s.white_fraction = (long double)s.white / (long double)s.pixels;
    s.mean_error = s.output_mean - s.input_mean;
  }
  *out = s;
  return DATAMUNGE_OK;
}
