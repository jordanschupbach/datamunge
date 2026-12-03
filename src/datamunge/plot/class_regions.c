/** @file class_regions.c
 *  @brief Class-region shading and colour tints (class_regions.h).
 */
#include <datamunge/plot/class_regions.h>

#include <datamunge/base/alloc.h>

#include <stdint.h>

/* One channel mixed with white (C++: `static_cast<std::uint8_t>(c + (255 - c) * fraction + 0.5)`). */
static int mix(int channel, double fraction) {
  const uint8_t c = (uint8_t)channel;
  return (uint8_t)(c + (255 - c) * fraction + 0.5);
}

datamunge_plot_RGB datamunge_plot_tint(datamunge_plot_RGB color, double fraction) {
  datamunge_plot_RGB out;
  out.r = mix(color.r, fraction);
  out.g = mix(color.g, fraction);
  out.b = mix(color.b, fraction);
  out.alpha = 1.0;
  return out;
}

/* std::min as libstdc++ defines its result. */
static double min_d(double a, double b) { return b < a ? b : a; }

datamunge_status datamunge_plot_add_class_regions(datamunge_plot_PlotBuilder* p, datamunge_plot_ClassifyFn classify,
                                                  void* user, double x_min, double x_max, double y_min, double y_max,
                                                  size_t resolution, const datamunge_plot_RGB* fills, size_t nfills) {
  const double x_lo = x_min, x_hi = x_max, y_lo = y_min, y_hi = y_max;
  if (!(x_hi > x_lo && y_hi > y_lo)) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_class_regions: box must be increasing");
  }
  if (resolution < 2) resolution = 2;
  const double dx = (x_hi - x_lo) / (double)resolution;
  const double dy = (y_hi - y_lo) / (double)resolution;
  /* Cell-centre x of a row, and the classes of the current row. */
  if (resolution > SIZE_MAX / (sizeof(double) + sizeof(size_t))) {
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  double* xs = (double*)datamunge_alloc(resolution * (sizeof(double) + sizeof(size_t)));
  if (!xs) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  size_t* classes = (size_t*)(void*)(xs + resolution);
  for (size_t gx = 0; gx < resolution; ++gx) xs[gx] = x_lo + ((double)gx + 0.5) * dx;
  datamunge_status st = DATAMUNGE_OK;
  for (size_t gy = 0; gy < resolution && st == DATAMUNGE_OK; ++gy) {
    const double y = y_lo + ((double)gy + 0.5) * dy;
    size_t done = 0;
    st = classify(user, xs, resolution, y, classes, &done);
    /* On failure, the cells classified before it are processed as usual, without closing the row. */
    const size_t end = st == DATAMUNGE_OK ? resolution + 1 : (done < resolution ? done : resolution);
    size_t run_start = 0, run_class = SIZE_MAX;
    for (size_t gx = 0; gx < end; ++gx) {
      const size_t cls = gx < resolution ? classes[gx] : SIZE_MAX;
      if (cls == run_class) continue;
      if (run_class < nfills) {
        const double left = x_lo + (double)run_start * dx;
        const double right = min_d(x_hi, x_lo + ((double)gx + 0.25) * dx);
        const double bottom = y_lo + (double)gy * dy;
        const double top = min_d(y_hi, bottom + 1.25 * dy);
        const double px[4] = {left, right, right, left};
        const double py[4] = {bottom, bottom, top, top};
        const datamunge_status drawn = datamunge_plot_polygon(p, px, 4, py, 4, fills[run_class], true);
        if (drawn != DATAMUNGE_OK) {
          st = drawn;
          break;
        }
      }
      run_start = gx;
      run_class = cls;
    }
  }
  datamunge_free(xs);
  if (st != DATAMUNGE_OK) return st;
  datamunge_plot_PlotSettings* s = datamunge_plot_settings(p);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(s, x_lo, x_hi));
  return datamunge_plot_PlotSettings_set_y_limits(s, y_lo, y_hi);
}
