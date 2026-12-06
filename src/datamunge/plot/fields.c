/** @file fields.c
 *  @brief Native planar field sampling and Runge–Kutta paths.
 */
#include <datamunge/plot/fields.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>

#include <math.h>

/** @brief Number of integration steps traced in each direction for a plotted seed. */
enum { TRACE_STEPS = 400 /**< Maximum steps per forward or backward curve. */ };

/** @brief Column-major scratch with an optionally borrowed initial buffer. */
typedef struct Samples {
  double* values;  /**< Column zero, followed by the other columns. */
  size_t capacity; /**< Number of entries reserved per column. */
  size_t size;     /**< Number of active entries per column. */
  bool owned;      /**< Whether values must be released by the allocator. */
} Samples;

/** @brief Accesses one sample column. The buffer must be allocated. */
static double* column(Samples samples, size_t k) { return samples.values + k * samples.capacity; }

/** @brief Releases storage grown by this unit. */
static void release(Samples samples) { if (samples.owned) datamunge_free(samples.values); }

/** @brief Grows all columns together, preserving samples and borrowing nothing from the old buffer. */
static datamunge_status grow(Samples* samples, size_t n) {
  const size_t limit = SIZE_MAX / sizeof(double) / n;
  if (samples->capacity >= limit)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot field has too many samples");
  const size_t capacity = samples->capacity == 0 ? 16
      : samples->capacity <= limit / 2 ? samples->capacity * 2 : limit;
  double* storage = datamunge_alloc(capacity * n * sizeof(*storage));
  if (!storage) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate plot field samples");
  if (samples->size) {
    for (size_t i = 0; i < n; ++i)
      memcpy(storage + i * capacity, column(*samples, i), samples->size * sizeof(*storage));
  }
  release(*samples);
  samples->values = storage;
  samples->capacity = capacity;
  samples->owned = true;
  return DATAMUNGE_OK;
}

/** @brief Appends a sample containing an arrow origin and vector. */
static datamunge_status append_arrow(Samples* samples, const double values[4]) {
  if (samples->size == samples->capacity) DATAMUNGE_TRY(grow(samples, 4));
  for (size_t i = 0; i < 4; ++i) column(*samples, i)[samples->size] = values[i];
  ++samples->size;
  return DATAMUNGE_OK;
}

/** @brief Appends a horizontal and vertical point to a traced path. */
static inline datamunge_status append_point(Samples* samples, double x, double y) {
  if (samples->size == samples->capacity) DATAMUNGE_TRY(grow(samples, 2));
  samples->values[samples->size] = x;
  samples->values[samples->capacity + samples->size] = y;
  ++samples->size;
  return DATAMUNGE_OK;
}

/** @brief Returns the larger value, keeping the initial value on ties or an unordered second input. */
static double larger(double a, double b) { return a < b ? b : a; }

/** @brief Validates a finite increasing plotting rectangle. */
static datamunge_status require_box(const double box[4], const char* who) {
  if (!box || !(box[1] > box[0] && box[3] > box[2]) ||
      !isfinite(box[0]) || !isfinite(box[1]) || !isfinite(box[2]) || !isfinite(box[3]))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: box must be finite and increasing", who);
  return DATAMUNGE_OK;
}

/** @brief Tests box membership with tolerance proportional to each axis span. */
static bool inside(const double box[4], double x, double y) {
  const double ex = 1e-12 * (box[1] - box[0]), ey = 1e-12 * (box[3] - box[2]);
  return x >= box[0] - ex && x <= box[1] + ex && y >= box[2] - ey && y <= box[3] + ey;
}

/** @brief Sets the visible region after successfully emitting field layers. */
static datamunge_status set_box(datamunge_plot_PlotBuilder* plot, const double box[4]) {
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, box[0], box[1]));
  return datamunge_plot_PlotSettings_set_y_limits(settings, box[2], box[3]);
}

/** @brief Draws nonempty four-column samples as x, y, dx, dy arrows. */
static datamunge_status arrows(datamunge_plot_PlotBuilder* plot, Samples a, double head,
    datamunge_plot_RGB color, double stroke) {
  if (!a.size) return DATAMUNGE_OK;
  return datamunge_plot_arrows(plot, column(a, 0), a.size, column(a, 1), a.size, column(a, 2), a.size,
      column(a, 3), a.size, head, color, stroke);
}

/** @brief Samples the field and applies the same scale to both vector components. */
static datamunge_status vector_field(datamunge_plot_PlotBuilder* plot, datamunge_plot_VectorField2D field,
    void* user, const double box[4], size_t n, datamunge_plot_RGB color, double fill,
    double* out_scale, Samples* a) {
  n = n < 2 ? 2 : n;
  const double w = (box[1] - box[0]) / (double)n, h = (box[3] - box[2]) / (double)n;
  double longest = 0.0;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t j = 0; j < n; ++j) {
    for (size_t i = 0; i < n; ++i) {
      const double x = box[0] + ((double)i + 0.5) * w, y = box[2] + ((double)j + 0.5) * h;
      const datamunge_plot_FieldVector f = field(user, x, y, &status);
      if (status != DATAMUNGE_OK) return status;
      if (!isfinite(f.u) || !isfinite(f.v)) continue;
      const double row[4] = {x, y, f.u, f.v};
      DATAMUNGE_TRY(append_arrow(a, row));
      longest = larger(longest, hypot(f.u / w, f.v / h));
    }
  }
  const double scale = longest > 0.0 ? fill / longest : 1.0;
  if (a->size) {
    double* u = column(*a, 2);
    double* v = column(*a, 3);
    for (size_t i = 0; i < a->size; ++i) {
      u[i] *= scale;
      v[i] *= scale;
    }
  }
  DATAMUNGE_TRY(arrows(plot, *a, 0.3, color, 1.2));
  DATAMUNGE_TRY(set_box(plot, box));
  *out_scale = scale;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_add_vector_field(datamunge_plot_PlotBuilder* plot,
    datamunge_plot_VectorField2D field, void* user, const double box[4], size_t n,
    datamunge_plot_RGB color, double fill, double* out_scale) {
  DATAMUNGE_TRY(require_box(box, "add_vector_field"));
  if (!plot || !field || !out_scale)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_vector_field: missing plot, field or scale");
  Samples a = {0};
  const datamunge_status status = vector_field(plot, field, user, box, n, color, fill, out_scale, &a);
  release(a);
  return status;
}

/** @brief Appends a trace beginning at start, with classical RK4 samples in their original order. */
static datamunge_status trace(datamunge_plot_VectorField2D field, void* user,
    const double start[2], const double box[4], double step, size_t max_steps, Samples* path) {
  DATAMUNGE_TRY(append_point(path, start[0], start[1]));
  if (!inside(box, start[0], start[1])) return DATAMUNGE_OK;
  double x = start[0], y = start[1];
  const double tiny = 1e-9 * larger(box[1] - box[0], box[3] - box[2]);
  datamunge_status status = DATAMUNGE_OK;
  for (size_t k = 0; k < max_steps; ++k) {
    const datamunge_plot_FieldVector k1 = field(user, x, y, &status);
    if (status != DATAMUNGE_OK) return status;
    const datamunge_plot_FieldVector k2 = field(user, x + 0.5 * step * k1.u, y + 0.5 * step * k1.v, &status);
    if (status != DATAMUNGE_OK) return status;
    const datamunge_plot_FieldVector k3 = field(user, x + 0.5 * step * k2.u, y + 0.5 * step * k2.v, &status);
    if (status != DATAMUNGE_OK) return status;
    const datamunge_plot_FieldVector k4 = field(user, x + step * k3.u, y + step * k3.v, &status);
    if (status != DATAMUNGE_OK) return status;
    const double nx = x + step / 6 * (k1.u + 2 * k2.u + 2 * k3.u + k4.u);
    const double ny = y + step / 6 * (k1.v + 2 * k2.v + 2 * k3.v + k4.v);
    if (!isfinite(nx) || !isfinite(ny) || !inside(box, nx, ny)) break;
    const double dx = nx - x, dy = ny - y;
    if (fabs(dx) < tiny && fabs(dy) < tiny && hypot(dx, dy) < tiny) break;
    x = nx;
    y = ny;
    DATAMUNGE_TRY(append_point(path, x, y));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_streamline(datamunge_plot_VectorField2D field, void* user,
    const double start[2], const double box[4], double step, size_t max_steps, datamunge_plot_Streamline* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "streamline: missing output");
  *out = (datamunge_plot_Streamline){0};
  if (!field || !start || !box)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "streamline: missing field, start or box");
  Samples path = {0};
  const datamunge_status status = trace(field, user, start, box, step, max_steps, &path);
  if (status == DATAMUNGE_OK)
    *out = (datamunge_plot_Streamline){path.values, column(path, 1), path.size};
  else release(path);
  return status;
}

/** @brief Samples speeds, emits bidirectional seeded curves, then draws their arrowheads. */
static datamunge_status streamlines(datamunge_plot_PlotBuilder* plot, datamunge_plot_VectorField2D field,
    void* user, const double box[4], size_t n, datamunge_plot_RGB color, size_t* out_count, Samples* heads) {
  n = n ? n : 1;
  const double w = box[1] - box[0], h = box[3] - box[2];
  double vmax = 0.0;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t j = 0; j < 9; ++j)
    for (size_t i = 0; i < 9; ++i) {
      const datamunge_plot_FieldVector f =
          field(user, box[0] + ((double)i + 0.5) * w / 9, box[2] + ((double)j + 0.5) * h / 9, &status);
      if (status != DATAMUNGE_OK) return status;
      if (isfinite(f.u) && isfinite(f.v)) vmax = larger(vmax, hypot(f.u, f.v));
    }
  const double span = h < w ? h : w;
  const double step = (vmax > 0.0 ? span / vmax : 1.0) / (40.0 * (double)n);
  size_t drawn = 0;
  double back_storage[2 * (TRACE_STEPS + 1)], forward_storage[2 * (TRACE_STEPS + 1)];
  double x[2 * TRACE_STEPS + 1], y[2 * TRACE_STEPS + 1];
  for (size_t j = 0; j < n; ++j) {
    for (size_t i = 0; i < n; ++i) {
      const double seed[2] = {box[0] + ((double)i + 0.5) * w / (double)n,
          box[2] + ((double)j + 0.5) * h / (double)n};
      Samples back = {back_storage, TRACE_STEPS + 1, 0, false};
      Samples forward = {forward_storage, TRACE_STEPS + 1, 0, false};
      DATAMUNGE_TRY(trace(field, user, seed, box, -step, TRACE_STEPS, &back));
      DATAMUNGE_TRY(trace(field, user, seed, box, step, TRACE_STEPS, &forward));
      const size_t count = back.size + forward.size - 1;
      if (count < 2) continue;
      for (size_t k = 0; k < back.size; ++k) {
        x[k] = column(back, 0)[back.size - 1 - k];
        y[k] = column(back, 1)[back.size - 1 - k];
      }
      memcpy(x + back.size, column(forward, 0) + 1, (forward.size - 1) * sizeof(*x));
      memcpy(y + back.size, column(forward, 1) + 1, (forward.size - 1) * sizeof(*y));
      DATAMUNGE_TRY(datamunge_plot_line(plot, x, count, y, count, (datamunge_text){0}, color, 1.2));
      ++drawn;
      if (forward.size > 3) {
        const size_t m = forward.size / 2;
        const double* fx = column(forward, 0);
        const double* fy = column(forward, 1);
        const double head[] = {fx[m - 1], fy[m - 1], fx[m] - fx[m - 1], fy[m] - fy[m - 1]};
        DATAMUNGE_TRY(append_arrow(heads, head));
      }
    }
  }
  if (heads->size) {
    double* u = column(*heads, 2);
    double* v = column(*heads, 3);
    for (size_t k = 0; k < heads->size; ++k) {
      const double length = hypot(u[k] / w, v[k] / h);
      if (length > 0.0) {
        u[k] *= 0.025 / length;
        v[k] *= 0.025 / length;
      }
    }
  }
  DATAMUNGE_TRY(arrows(plot, *heads, 1.0, color, 1.2));
  DATAMUNGE_TRY(set_box(plot, box));
  *out_count = drawn;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_add_streamlines(datamunge_plot_PlotBuilder* plot,
    datamunge_plot_VectorField2D field, void* user, const double box[4], size_t n,
    datamunge_plot_RGB color, size_t* out_count) {
  DATAMUNGE_TRY(require_box(box, "add_streamlines"));
  if (!plot || !field || !out_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_streamlines: missing plot, field or count");
  Samples heads = {0};
  const datamunge_status status = streamlines(plot, field, user, box, n, color, out_count, &heads);
  release(heads);
  return status;
}

/** @brief Returns the maximum point radius in a two-column coordinate view. */
static double radius(datamunge_cmat_f64 points) {
  double largest = 0.0;
  for (size_t i = 0; i < points.rows; ++i)
    largest = larger(largest, hypot(datamunge_cmat_f64_get(points, i, 0), datamunge_cmat_f64_get(points, i, 1)));
  return largest;
}

double datamunge_plot_biplot_scale(datamunge_cmat_f64 scores, datamunge_cmat_f64 loadings, double share) {
  const double s = radius(scores), l = radius(loadings);
  return l > 0.0 && s > 0.0 ? share * s / l : 1.0;
}

datamunge_status datamunge_plot_add_biplot_arrows(datamunge_plot_PlotBuilder* plot,
    datamunge_cmat_f64 loadings, const datamunge_text* labels, size_t n_labels, double scale, datamunge_plot_RGB color) {
  if (n_labels != loadings.rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_biplot_arrows: one label per loading");
  if (!n_labels) return DATAMUNGE_OK;
  if (!plot || !labels || loadings.cols != 2 || !loadings.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_biplot_arrows: missing plot, labels or two-column loadings");
  if (n_labels > SIZE_MAX / sizeof(double) / 4)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "add_biplot_arrows: too many loadings");
  double* storage = datamunge_calloc(n_labels * 4, sizeof(*storage));
  if (!storage) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate biplot arrows");
  Samples a = {storage, n_labels, n_labels, true};
  double* dx = column(a, 2);
  double* dy = column(a, 3);
  for (size_t i = 0; i < n_labels; ++i) {
    dx[i] = scale * datamunge_cmat_f64_get(loadings, i, 0);
    dy[i] = scale * datamunge_cmat_f64_get(loadings, i, 1);
  }
  datamunge_status status = arrows(plot, a, 0.08, color, 1.5);
  for (size_t i = 0; status == DATAMUNGE_OK && i < n_labels; ++i)
    status = datamunge_plot_text(plot, dx[i] * 1.12, dy[i] * 1.12, labels[i], color, 12.0, 0.5);
  release(a);
  return status;
}
