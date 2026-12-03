/** @file pcnn.c
 *  @brief Validated synchronous PCNN kernel with optional cell capture (see pcnn.h). */
#include <datamunge/algorithms/pcnn.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

void datamunge_algorithms_PCNNTrace_free(datamunge_algorithms_PCNNTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->pulses);
  datamunge_free(trace->time_signature);
  datamunge_free(trace->first_fire);
  datamunge_free(trace->cells);
  memset(trace, 0, sizeof *trace);
}

/** @brief Multiplies counts without wraparound. */
static datamunge_status pcnn_mul(size_t x, size_t y, size_t* out) {
  if (y && x > SIZE_MAX / y) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PCNN count overflow");
  *out = x * y;
  return DATAMUNGE_OK;
}

/** @brief Allocates @p count elements of @p size bytes, zero-filled. */
static void* pcnn_calloc(size_t count, size_t size) { return datamunge_calloc(count ? count : 1, size); }

/** @brief Validates, admits and runs the model; optionally records every update. */
static datamunge_status pcnn_kernel(const double* const* image, const size_t* widths, size_t row_count,
                                    const datamunge_algorithms_PCNNParameters* p,
                                    datamunge_algorithms_PCNNOptions options, bool capture,
                                    datamunge_algorithms_PCNNTrace* t) {
  if (p->iterations > (size_t)INT_MAX || row_count > (size_t)INT_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PCNN iteration/index range");
  if (!isfinite(p->beta) || p->beta < 0 || !isfinite(p->threshold_gain) || p->threshold_gain < 0 ||
      !isfinite(p->initial_threshold) || p->initial_threshold < 0 || !isfinite(p->threshold_decay) ||
      p->threshold_decay < 0 || p->threshold_decay > 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PCNN parameters");
  const size_t width = row_count ? widths[0] : 0;
  if (width > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PCNN column index");
  for (size_t i = 0; i < row_count; ++i) {
    if (widths[i] != width) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PCNN rectangular image required");
    for (size_t j = 0; j < width; ++j) {
      const double v = image[i][j];
      if (!isfinite(v) || v < 0)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PCNN finite nonnegative input required");
    }
  }
  size_t pixels = 0, output = 0, records = 0;
  DATAMUNGE_TRY(pcnn_mul(row_count, width, &pixels));
  if (pixels > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PCNN signature count range");
  DATAMUNGE_TRY(pcnn_mul(pixels, p->iterations + 1, &output));
  if (output > SIZE_MAX - p->iterations) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PCNN output count");
  if (pixels && options.max_output_entries && output + p->iterations > options.max_output_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PCNN output policy");
  if (capture && options.max_trace_records) {
    DATAMUNGE_TRY(pcnn_mul(pixels, p->iterations, &records));
    if (records > options.max_trace_records) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PCNN trace policy");
  }
  const size_t rows = row_count, cols = width;
  if (rows == 0 || cols == 0) return DATAMUNGE_OK;
  const size_t iters = p->iterations;
  const size_t maps = pixels * iters;
  double* theta = (double*)pcnn_calloc(pixels, sizeof(double));
  t->first_fire = (int*)pcnn_calloc(pixels, sizeof(int));
  t->pulses = (int*)pcnn_calloc(maps, sizeof(int));
  t->time_signature = (int*)pcnn_calloc(iters, sizeof(int));
  if (capture) t->cells = (datamunge_algorithms_PCNNCell*)pcnn_calloc(maps, sizeof(datamunge_algorithms_PCNNCell));
  int* zero = (int*)pcnn_calloc(pixels, sizeof(int));
  datamunge_status st = DATAMUNGE_OK;
  if (!theta || !t->first_fire || !t->pulses || !t->time_signature || (capture && !t->cells) || !zero) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "PCNN: out of memory");
    goto done;
  }
  t->rows = rows;
  t->cols = cols;
  for (size_t k = 0; k < pixels; ++k) theta[k] = p->initial_threshold;
  for (size_t n = 1; n <= iters; ++n) {
    const int* Y = n == 1 ? zero : t->pulses + (n - 2) * pixels;
    int* Ynext = t->pulses + (n - 1) * pixels;
    int fired = 0;
    for (size_t i = 0; i < rows; ++i)
      for (size_t j = 0; j < cols; ++j) {
        double L = 0.0;
        for (int di = -1; di <= 1; ++di)
          for (int dj = -1; dj <= 1; ++dj) {
            if (di == 0 && dj == 0) continue;
            const int ni = (int)i + di, nj = (int)j + dj;
            if (ni >= 0 && ni < (int)rows && nj >= 0 && nj < (int)cols) L += Y[(size_t)ni * cols + (size_t)nj];
          }
        const double U = image[i][j] * (1.0 + p->beta * L);
        double* th = &theta[i * cols + j];
        const double before = *th;
        *th *= p->threshold_decay;
        const double decayed = *th;
        if (!isfinite(U) || !isfinite(decayed)) {
          st = datamunge_error(DATAMUNGE_OVERFLOW, "PCNN activity/threshold overflow");
          goto done;
        }
        const int y = (U > *th) ? 1 : 0;
        if (y) {
          *th += p->threshold_gain;
          ++fired;
          if (t->first_fire[i * cols + j] == 0) t->first_fire[i * cols + j] = (int)n;
        }
        if (!isfinite(*th)) {
          st = datamunge_error(DATAMUNGE_OVERFLOW, "PCNN threshold jump overflow");
          goto done;
        }
        if (capture) {
          const datamunge_algorithms_PCNNCell c = {n, i, j, L, U, before, decayed, y, *th};
          t->cells[t->cell_count++] = c;
        }
        Ynext[i * cols + j] = y;
      }
    t->time_signature[n - 1] = fired;
    t->iterations = n;
  }
done:
  datamunge_free(theta);
  datamunge_free(zero);
  return st;
}

/** @brief Runs the kernel into @p out, zeroing it on failure. */
static datamunge_status pcnn_run(const double* const* rows, const size_t* widths, size_t row_count,
                                 const datamunge_algorithms_PCNNParameters* params,
                                 datamunge_algorithms_PCNNOptions options, bool capture,
                                 datamunge_algorithms_PCNNTrace* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status st = pcnn_kernel(rows, widths, row_count, params, options, capture, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_PCNNTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_pcnn_run(const double* const* rows, const size_t* widths, size_t row_count,
                                               const datamunge_algorithms_PCNNParameters* params,
                                               datamunge_algorithms_PCNNTrace* out) {
  const datamunge_algorithms_PCNNOptions defaults = {10000000u, 1000000u};
  return pcnn_run(rows, widths, row_count, params, defaults, false, out);
}

datamunge_status datamunge_algorithms_pcnn_trace(const double* const* rows, const size_t* widths, size_t row_count,
                                                 const datamunge_algorithms_PCNNParameters* params,
                                                 datamunge_algorithms_PCNNOptions options,
                                                 datamunge_algorithms_PCNNTrace* out) {
  return pcnn_run(rows, widths, row_count, params, options, true, out);
}
