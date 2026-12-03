/** @file sobel.c
 *  @brief Finite checked Sobel correlation and threshold summaries. */
#include <datamunge/algorithms/sobel.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status validate(const double* image, size_t rows, size_t cols, size_t limit) {
  if (cols && rows > SIZE_MAX / cols) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "sobel: cells capacity");
  if (limit && rows * cols > limit) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "sobel: cells policy");
  for (size_t i = 0; i < rows * cols; ++i)
    if (!isfinite(image[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sobel: finite intensity");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_sobel_run(const double* image, size_t rows, size_t cols,
                                                datamunge_algorithms_SobelOptions o, int capture,
                                                datamunge_algorithms_SobelRun* r) {
  DATAMUNGE_TRY(validate(image, rows, cols, o.max_pixels));
  const size_t interior = rows > 2 && cols > 2 ? (rows - 2) * (cols - 2) : 0;
  if (interior > SIZE_MAX / 19 || (capture && o.max_history_values && interior * 19 > o.max_history_values))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "sobel: capture/work geometry");
  memset(r, 0, sizeof *r);
  r->rows = rows;
  r->cols = cols;
  const size_t cells = rows * cols, alloc = (cells ? cells : 1) * sizeof(double);
  r->gx = (double*)datamunge_alloc(alloc);
  r->gy = (double*)datamunge_alloc(alloc);
  r->magnitude = (double*)datamunge_alloc(alloc);
  if (capture && interior)
    r->history = (datamunge_algorithms_SobelPixel*)datamunge_alloc(interior * sizeof *r->history);
  if (!r->gx || !r->gy || !r->magnitude || (capture && interior && !r->history)) {
    datamunge_algorithms_SobelRun_free(r);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  for (size_t i = 0; i < cells; ++i) r->gx[i] = r->gy[i] = r->magnitude[i] = 0;
  static const int kx[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1}, ky[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};
  for (size_t row = 1; row + 1 < rows; ++row)
    for (size_t col = 1; col + 1 < cols; ++col) {
      datamunge_algorithms_SobelPixel p;
      memset(&p, 0, sizeof p);
      p.row = row;
      p.column = col;
      for (size_t i = 0; i < 9; ++i) {
        const double v = image[(row - 1 + i / 3) * cols + (col - 1 + i % 3)];
        p.horizontal_terms[i] = v * kx[i];
        p.vertical_terms[i] = v * ky[i];
        p.gx += p.horizontal_terms[i];
        p.gy += p.vertical_terms[i];
        ++r->sample_visits;
      }
      p.magnitude = hypot(p.gx, p.gy);
      if (!isfinite(p.gx) || !isfinite(p.gy) || !isfinite(p.magnitude)) {
        datamunge_algorithms_SobelRun_free(r);
        return datamunge_error(DATAMUNGE_OVERFLOW, "sobel: response range");
      }
      r->gx[row * cols + col] = p.gx;
      r->gy[row * cols + col] = p.gy;
      r->magnitude[row * cols + col] = p.magnitude;
      if (r->maximum_magnitude < p.magnitude) r->maximum_magnitude = p.magnitude;
      ++r->interior_pixels;
      if (capture) r->history[r->history_size++] = p;
    }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_SobelRun_free(datamunge_algorithms_SobelRun* run) {
  if (!run) return;
  datamunge_free(run->gx);
  datamunge_free(run->gy);
  datamunge_free(run->magnitude);
  datamunge_free(run->history);
  memset(run, 0, sizeof *run);
}

datamunge_status datamunge_algorithms_sobel_edges(const double* m, size_t rows, size_t cols, double fraction,
                                                  datamunge_algorithms_SobelEdges* out) {
  DATAMUNGE_TRY(validate(m, rows, cols, 1000000));
  if (!isfinite(fraction) || fraction < 0 || fraction > 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sobel: threshold fraction");
  memset(out, 0, sizeof *out);
  const size_t cells = rows * cols;
  for (size_t i = 0; i < cells; ++i) {
    if (m[i] < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sobel: negative magnitude");
    if (out->maximum < m[i]) out->maximum = m[i];
  }
  out->threshold = fraction * out->maximum;
  size_t count = 0;
  for (size_t i = 0; i < cells; ++i)
    if (m[i] > out->threshold) ++count;
  if (count) {
    out->pixels = (size_t*)datamunge_alloc(2 * count * sizeof(size_t));
    if (!out->pixels) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < cols; ++j)
      if (m[i * cols + j] > out->threshold) {
        out->pixels[2 * out->pixels_size] = i;
        out->pixels[2 * out->pixels_size + 1] = j;
        ++out->pixels_size;
      }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_SobelEdges_free(datamunge_algorithms_SobelEdges* edges) {
  if (!edges) return;
  datamunge_free(edges->pixels);
  memset(edges, 0, sizeof *edges);
}

void datamunge_algorithms_sobel_square_example(double out[1024]) {
  for (size_t i = 0; i < 32; ++i)
    for (size_t j = 0; j < 32; ++j) out[i * 32 + j] = i >= 8 && i < 24 && j >= 8 && j < 24 ? 255 : 0;
}
