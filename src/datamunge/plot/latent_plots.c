/** @file latent_plots.c
 *  @brief Latent code interpolation and diagram primitives over grayscale image tiles.
 */
#include <datamunge/plot/latent_plots.h>

#include <datamunge/base/alloc.h>

#include <fenv.h>
#include <math.h>

/** @brief Writes one weighted code, using unit stride directly for packed inputs. */
static void interpolate_row(double* restrict row, datamunge_cvec_f64 from, datamunge_cvec_f64 to,
    double wa, double wb) {
  if (from.stride == 1 && to.stride == 1) {
    for (size_t j = 0; j < from.size; ++j) row[j] = wa * from.data[j] + wb * to.data[j];
  } else {
    for (size_t j = 0; j < from.size; ++j)
      row[j] = wa * datamunge_cvec_f64_get(from, j) + wb * datamunge_cvec_f64_get(to, j);
  }
}

datamunge_status datamunge_plot_interpolate_codes(datamunge_cvec_f64 from, datamunge_cvec_f64 to,
    size_t steps, bool spherical, datamunge_mat_f64* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "interpolate_codes: missing output");
  *out = (datamunge_mat_f64){0};
  if (!from.size || from.size != to.size || !from.data || !to.data || steps < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "interpolate_codes: need equal nonempty codes and steps >= 2");
  if (from.size > SIZE_MAX / sizeof(double) / steps || from.size * steps > PTRDIFF_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "interpolate_codes: output is too large");
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t j = 0; j < from.size; ++j) {
    const double a = datamunge_cvec_f64_get(from, j), b = datamunge_cvec_f64_get(to, j);
    if (!isfinite(a) || !isfinite(b))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "interpolate_codes: values must be finite");
    dot += a * b;
    na += a * a;
    nb += b * b;
  }
  double cosine = na > 0.0 && nb > 0.0 ? dot / sqrt(na * nb) : 1.0;
  cosine = cosine < -1.0 ? -1.0 : cosine > 1.0 ? 1.0 : cosine;
  const double omega = acos(cosine);
  const double sine = spherical ? sin(omega) : 0.0;
  const bool slerp = sine > 1e-9;
  double* codes = datamunge_alloc(steps * from.size * sizeof(*codes));
  if (!codes) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate interpolated codes");
  for (size_t i = 0; i < steps; ++i) {
    const double t = (double)i / (double)(steps - 1);
    const double wa = slerp ? sin((1.0 - t) * omega) / sine : 1.0 - t;
    const double wb = slerp ? sin(t * omega) / sine : t;
    interpolate_row(codes + i * from.size, from, to, wa, wb);
  }
  *out = datamunge_mat_f64_of(codes, steps, from.size);
  return DATAMUNGE_OK;
}

/** @brief Formats a lattice coordinate with general notation and a typographic minus. */
static datamunge_text tick(double value, char buffer[64]) {
  const double normalized = fabs(value) < 1e-12 ? 0.0 : value;
  /* C++ std::format's general presentation uses nearest rounding even after fesetround(). */
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  const int size = datamunge_text_snprintf(buffer + 2, 62, "%g", normalized);
  if (restore) fesetround(rounding);
  if (size < 0 || size >= 62) return (datamunge_text){0};
  if (buffer[2] != '-') return datamunge_text_n(buffer + 2, (size_t)size);
  memcpy(buffer, "−", 3);
  return datamunge_text_n(buffer, (size_t)size + 2);
}

/** @brief Appends a direction arrow to a borrowed axis name and emits its diagram label. */
static datamunge_status axis_label(datamunge_plot_Diagram* d, datamunge_plot_DiagramPoint point,
    datamunge_text axis, datamunge_text suffix, datamunge_plot_RGB ink) {
  datamunge_text_buffer label = {0};
  datamunge_text_append(&label, axis);
  datamunge_text_append(&label, suffix);
  const datamunge_status status = label.failed
      ? datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate latent axis label")
      : datamunge_plot_Diagram_label(d, point, datamunge_text_n(label.data, label.size), 13.0, ink);
  datamunge_text_buffer_free(&label);
  return status;
}

/** @brief Emits consecutive tiles, tick values, axis labels, and the optional title. */
static datamunge_status draw_grid(datamunge_plot_Diagram* d, const datamunge_cvec_f64* images,
    size_t height, size_t width, datamunge_cvec_f64 x, datamunge_cvec_f64 y, datamunge_text title,
    const datamunge_text axes[2], size_t levels, datamunge_plot_RGB* cells) {
  const double tile = 0.62, gap = 0.04, stride = tile + gap;
  const size_t pixels = height * width;
  for (size_t r = 0; r < y.size; ++r)
    for (size_t c = 0; c < x.size; ++c) {
      const datamunge_cvec_f64 image = images[r * x.size + c];
      if (image.size != pixels || !image.data)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_latent_grid: images must be height × width");
      for (size_t i = 0; i < pixels; ++i) {
        const double v = datamunge_cvec_f64_get(image, i);
        if (!isfinite(v))
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_latent_grid: values must be finite");
        const double t = v < 0.0 ? 0.0 : 1.0 < v ? 1.0 : v;
        const double q = levels > 1 ? round(t * (double)(levels - 1)) / (double)(levels - 1) : t;
        const int g = (int)lround(255 * q);
        cells[i] = (datamunge_plot_RGB){g, g, g, 1.0};
      }
      const datamunge_plot_DiagramPoint top_left = {(double)c * stride, (double)(r + 1) * stride - gap};
      DATAMUNGE_TRY(datamunge_plot_Diagram_raster(d, top_left, tile / (double)width, tile / (double)height,
          width, cells, pixels));
    }
  const datamunge_plot_RGB ink = {71, 85, 105, 1.0};
  char buffer[64];
  for (size_t c = 0; c < x.size; ++c) {
    const datamunge_plot_DiagramPoint p = {(double)c * stride + tile / 2, -0.2};
    DATAMUNGE_TRY(datamunge_plot_Diagram_label(d, p, tick(datamunge_cvec_f64_get(x, c), buffer), 11.0, ink));
  }
  for (size_t r = 0; r < y.size; ++r) {
    const datamunge_plot_DiagramPoint p = {-0.3, (double)r * stride + tile / 2};
    DATAMUNGE_TRY(datamunge_plot_Diagram_label(d, p, tick(datamunge_cvec_f64_get(y, r), buffer), 11.0, ink));
  }
  const double w = (double)x.size * stride - gap, h = (double)y.size * stride - gap;
  DATAMUNGE_TRY(axis_label(d, (datamunge_plot_DiagramPoint){w / 2, -0.55}, axes[0], datamunge_text_of(" →"), ink));
  DATAMUNGE_TRY(axis_label(d, (datamunge_plot_DiagramPoint){-0.8, h / 2}, axes[1], datamunge_text_of(" ↑"), ink));
  if (title.size) {
    const datamunge_plot_RGB title_ink = {15, 23, 42, 1.0};
    DATAMUNGE_TRY(datamunge_plot_Diagram_label(d, (datamunge_plot_DiagramPoint){w / 2, h + 0.4},
        title, 18.0, title_ink));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_latent_grid(const datamunge_cvec_f64* images, size_t count,
    size_t height, size_t width, datamunge_cvec_f64 x, datamunge_cvec_f64 y, datamunge_text title,
    const datamunge_text* axes, size_t n_axes, size_t levels, datamunge_plot_Diagram** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_latent_grid: missing output");
  *out = NULL;
  if (!x.size || !y.size || !height || !width || !images || !x.data || !y.data ||
      x.size > SIZE_MAX / y.size || count != x.size * y.size || !axes || n_axes != 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_latent_grid: need one image per lattice point and two axis labels");
  if (height > SIZE_MAX / sizeof(datamunge_plot_RGB) / width)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot_latent_grid: tile is too large");
  if (images[0].size != height * width)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_latent_grid: images must be height × width");
  datamunge_plot_Diagram* diagram;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(64, 1100, &diagram));
  datamunge_plot_RGB* cells = datamunge_alloc(height * width * sizeof(*cells));
  const datamunge_status status = cells ? draw_grid(diagram, images, height, width, x, y, title, axes, levels, cells)
      : datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate latent tile colors");
  datamunge_free(cells);
  if (status == DATAMUNGE_OK) *out = diagram;
  else datamunge_plot_Diagram_free(diagram);
  return status;
}
