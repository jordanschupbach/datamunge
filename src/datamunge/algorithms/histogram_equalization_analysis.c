/** @file histogram_equalization_analysis.c
 *  @brief Equalization test pattern, grouped histogram and image plot
 *         (see histogram_equalization_analysis.h). */
#include <datamunge/algorithms/histogram_equalization_analysis.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>

datamunge_status datamunge_algorithms_equalization_pattern(size_t rows, size_t columns,
                                                          datamunge_algorithms_EqualizationOptions options,
                                                          int* const* out_rows) {
  size_t pixels = 0;
  DATAMUNGE_TRY(datamunge_algorithms_equalization_dimensions(rows, columns, options, &pixels));
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < columns; ++j) out_rows[i][j] = 96 + (int)(((i % 64) * 7 + (j % 64) * 5) % 64);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_equalization_hist16(const size_t* histogram, size_t* out) {
  for (size_t k = 0; k < 16; ++k) out[k] = 0;
  for (size_t i = 0; i < 256; ++i) {
    size_t* n = &out[i / 16];
    if (histogram[i] > SIZE_MAX - *n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "equalization grouped count overflow");
    *n += histogram[i];
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_equalization_image_plot(datamunge_plot_PlotBuilder* p, const int* const* rows,
                                                             const size_t* row_sizes, size_t row_count,
                                                             datamunge_text title, size_t max_pixels) {
  datamunge_algorithms_EqualizationOptions geometry = {0, max_pixels};
  size_t pixels = 0;
  DATAMUNGE_TRY(datamunge_algorithms_equalization_geometry(row_sizes, row_count, geometry, &pixels));
  const size_t nr = row_count, nc = nr ? row_sizes[0] : 0;
  if (nr < 2 || nc < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "equalization image view needs at least2x2");
  double* buf = (double*)datamunge_alloc((nc + nr + nc * nr) * sizeof(double));
  datamunge_cvec_f64* z = (datamunge_cvec_f64*)datamunge_alloc(nc * sizeof(datamunge_cvec_f64));
  datamunge_plot_RGB* palette = (datamunge_plot_RGB*)datamunge_alloc(256 * sizeof(datamunge_plot_RGB));
  if (!buf || !z || !palette) {
    datamunge_free(buf);
    datamunge_free(z);
    datamunge_free(palette);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "equalization image plot");
  }
  double *x = buf, *y = buf + nc, *cells = y + nr;
  for (size_t j = 0; j < nc; ++j) x[j] = (double)j;
  for (size_t i = 0; i < nr; ++i) y[i] = (double)i;
  for (size_t j = 0; j < nc; ++j) z[j] = datamunge_cvec_f64_of(cells + j * nr, nr);
  for (size_t i = 0; i < nr; ++i)
    for (size_t j = 0; j < nc; ++j) {
      const int v = rows[i][j], t = v < 0 ? 0 : v; /* std::clamp(v, 0, 255) */
      cells[j * nr + (nr - 1 - i)] = 255 < t ? 255 : t;
    }
  for (int i = 0; i < 256; ++i) {
    /* As the original's RGBA{i, i, i, 255}: the fourth value is the (unclamped) opacity. */
    datamunge_plot_RGB c = {i, i, i, 255.0};
    palette[i] = c;
  }
  datamunge_status s = datamunge_plot_image(p, x, nc, y, nr, z, nc, palette, 256, 0, 255);
  datamunge_free(buf);
  datamunge_free(z);
  datamunge_free(palette);
  DATAMUNGE_TRY(s);
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title));
  datamunge_plot_settings(p)->hide_axes = true;
  return DATAMUNGE_OK;
}
