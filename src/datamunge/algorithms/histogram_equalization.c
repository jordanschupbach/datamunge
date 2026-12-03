/** @file histogram_equalization.c
 *  @brief Global CDF-min histogram equalization (histogram_equalization.h). */
#include <datamunge/algorithms/histogram_equalization.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

/* libstdc++ vector<std::vector<int>> / vector<int> max_size() bounds of the C++ API. */
#define ROWS_MAX ((size_t)PTRDIFF_MAX / (3 * sizeof(void*)))
#define INTS_MAX ((size_t)PTRDIFF_MAX / sizeof(int))

datamunge_status datamunge_algorithms_equalization_dimensions(size_t rows, size_t columns,
                                                              datamunge_algorithms_EqualizationOptions options,
                                                              size_t* pixels) {
  size_t p;
  if (columns && rows > SIZE_MAX / columns)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "equalization pixel count overflow");
  p = rows * columns;
  if ((options.max_rows && rows > options.max_rows) || (options.max_pixels && p > options.max_pixels))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "equalization complete input limit");
  *pixels = p;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_equalization_geometry(const size_t* row_sizes, size_t row_count,
                                                            datamunge_algorithms_EqualizationOptions options,
                                                            size_t* pixels) {
  const size_t columns = row_count ? row_sizes[0] : 0;
  size_t r;
  for (r = 0; r < row_count; ++r)
    if (row_sizes[r] != columns)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "equalization requires rectangular rows");
  return datamunge_algorithms_equalization_dimensions(row_count, columns, options, pixels);
}

static int clamp255(int v) { return v < 0 ? 0 : (255 < v ? 255 : v); }

datamunge_status datamunge_algorithms_histogram_equalize_trace(const int* const* rows, const size_t* row_sizes,
                                                               size_t row_count,
                                                               datamunge_algorithms_EqualizationOptions options,
                                                               datamunge_algorithms_EqualizationTrace* out) {
  datamunge_algorithms_EqualizationTrace* t = out;
  size_t i, j, v, running = 0;
  int found = 0;
  double denominator;
  memset(t, 0, sizeof(*t));
  DATAMUNGE_TRY(datamunge_algorithms_equalization_geometry(row_sizes, row_count, options, &t->pixels));
  t->rows = row_count;
  t->columns = row_count ? row_sizes[0] : 0;
  if (t->rows > ROWS_MAX || t->columns > INTS_MAX) {
    memset(t, 0, sizeof(*t));
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  }
  if (t->pixels) {
    if (t->pixels > SIZE_MAX / sizeof(int) || !(t->image = (int*)datamunge_alloc(t->pixels * sizeof(int)))) {
      memset(t, 0, sizeof(*t));
      return datamunge_error(DATAMUNGE_NO_MEMORY, "equalization: out of memory");
    }
  }
  for (i = 0; i < t->rows; ++i)
    for (j = 0; j < t->columns; ++j) {
      const int x = rows[i][j];
      const int c = clamp255(x);
      ++t->histogram[c];
      ++t->work.histogram_pixels;
      t->work.clamped_pixels += c != x;
    }
  for (v = 0; v < 256; ++v) {
    running += t->histogram[v];
    t->cdf[v] = running;
    if (!found && running) {
      t->cdf_min = running;
      found = 1;
    }
    ++t->work.cdf_bins;
  }
  t->identity_mapping = t->pixels == t->cdf_min;
  denominator = (double)(t->pixels - t->cdf_min);
  for (v = 0; v < 256; ++v) {
    if (denominator <= 0)
      t->mapping[v] = (int)v;
    else {
      double value = ((double)t->cdf[v] - (double)t->cdf_min) / denominator * 255.0;
      if (value < 0) value = 0;
      if (value > 255) value = 255;
      t->mapping[v] = (int)(value + .5);
    }
    ++t->work.mapping_bins;
  }
  for (i = 0; i < t->rows; ++i)
    for (j = 0; j < t->columns; ++j) {
      const int mapped = t->mapping[clamp255(rows[i][j])];
      t->image[i * t->columns + j] = mapped;
      ++t->output_histogram[mapped];
      ++t->work.output_pixels;
    }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_EqualizationTrace_free(datamunge_algorithms_EqualizationTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->image);
  memset(trace, 0, sizeof(*trace));
  trace->identity_mapping = 1;
}
