/** @file kabsch_analysis.c
 *  @brief Kabsch demo fixture and xy projection plot (see kabsch_analysis.h). */
#include <datamunge/algorithms/kabsch_analysis.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>

static const double kSource[3 * DATAMUNGE_ALGORITHMS_KABSCH_DEMO_POINTS] = {0, 0, 0, 2, 0, 0, 2, 1, 0,
                                                                           1, 2, 0, 0, 1, 1, 1, 1, 2};

void datamunge_algorithms_kabsch_demo_source(double* out) {
  for (size_t i = 0; i < 3 * DATAMUNGE_ALGORITHMS_KABSCH_DEMO_POINTS; ++i) out[i] = kSource[i];
}

datamunge_status datamunge_algorithms_kabsch_demo_target(double amplitude, double* out) {
  if (!isfinite(amplitude) || amplitude < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Kabsch fixture amplitude");
  const double pi = 3.141592653589793238462643383279502884; /* std::numbers::pi */
  const double ang = 40. * pi / 180., s = sin(ang), c = cos(ang), ax = 1 / sqrt(3.), ay = ax, az = ax;
  for (size_t i = 0; i < DATAMUNGE_ALGORITHMS_KABSCH_DEMO_POINTS; ++i) {
    const double* p = kSource + 3 * i;
    const double dot = ax * p[0] + ay * p[1] + az * p[2], n = amplitude * (i % 2 ? 1. : -1.);
    double* q = out + 3 * i;
    q[0] = p[0] * c + (ay * p[2] - az * p[1]) * s + ax * dot * (1 - c) + 5 + n;
    q[1] = p[1] * c + (az * p[0] - ax * p[2]) * s + ay * dot * (1 - c) - 2 - n;
    q[2] = p[2] * c + (ax * p[1] - ay * p[0]) * s + az * dot * (1 - c) + 1 + n;
    for (int k = 0; k < 3; ++k)
      if (!isfinite(q[k])) return datamunge_error(DATAMUNGE_OVERFLOW, "Kabsch fixture overflow");
  }
  return DATAMUNGE_OK;
}

/* std::midpoint for double, per the P0811R3 reference algorithm. */
static double kabsch_midpoint(double a, double b) {
  const double lo = DBL_MIN * 2, hi = DBL_MAX / 2;
  const double abs_a = a < 0 ? -a : a, abs_b = b < 0 ? -b : b;
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief Opaque RGB colour. */
static datamunge_plot_RGB kabsch_rgb(int r, int g, int b) {
  datamunge_plot_RGB c = {r, g, b, 1.0};
  return c;
}

datamunge_status datamunge_algorithms_kabsch_xy_plot(datamunge_plot_PlotBuilder* p, const double* source,
                                                     size_t n_source, const double* target, size_t n_target,
                                                     const double* aligned, size_t n_aligned, size_t max_pairs) {
  const size_t n = n_source;
  if (max_pairs && n > max_pairs) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Kabsch complete display ceiling");
  if (!n || n_target != n || n_aligned != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Kabsch display shape");
  double lo_x = source[0], hi_x = lo_x, lo_y = source[1], hi_y = lo_y;
  for (size_t i = 0; i < n; ++i) {
    const double* sets[3] = {source + 3 * i, target + 3 * i, aligned + 3 * i};
    for (int k = 0; k < 3; ++k) {
      const double* q = sets[k];
      if (!isfinite(q[0]) || !isfinite(q[1]) || !isfinite(q[2]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Kabsch nonfinite display");
      lo_x = q[0] < lo_x ? q[0] : lo_x;
      hi_x = hi_x < q[0] ? q[0] : hi_x;
      lo_y = q[1] < lo_y ? q[1] : lo_y;
      hi_y = hi_y < q[1] ? q[1] : hi_y;
    }
  }
  const double cx = kabsch_midpoint(lo_x, hi_x), cy = kabsch_midpoint(lo_y, hi_y);
  const long double sx = (long double)hi_x - lo_x, sy = (long double)hi_y - lo_y;
  const long double span = sx < sy ? sy : sx, wide = span > 0 ? span * .65L : 1;
  if (!isfinite(wide) || wide > DBL_MAX) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Kabsch display span");
  const double half = (double)wide;
  if (!isfinite(cx - half) || !isfinite(cx + half) || !isfinite(cy - half) || !isfinite(cy + half) ||
      cx - half >= cx + half || cy - half >= cy + half)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Kabsch padded display span");

  double* buf = (double*)datamunge_alloc(6 * n * sizeof(double));
  if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "Kabsch xy plot");
  double *sx_ = buf, *sy_ = sx_ + n, *tx = sy_ + n, *ty = tx + n, *axv = ty + n, *ayv = axv + n;
  for (size_t i = 0; i < n; ++i) {
    sx_[i] = source[3 * i];
    sy_[i] = source[3 * i + 1];
    tx[i] = target[3 * i];
    ty[i] = target[3 * i + 1];
    axv[i] = aligned[3 * i];
    ayv[i] = aligned[3 * i + 1];
  }
  datamunge_status s =
      datamunge_plot_points(p, sx_, n, sy_, n, datamunge_text_of("source"), kabsch_rgb(120, 120, 120), 5);
  if (s == DATAMUNGE_OK)
    s = datamunge_plot_points(p, tx, n, ty, n, datamunge_text_of("target"), kabsch_rgb(220, 38, 38), 6);
  if (s == DATAMUNGE_OK)
    s = datamunge_plot_points(p, axv, n, ayv, n, datamunge_text_of("aligned"), kabsch_rgb(22, 163, 74), 3);
  datamunge_free(buf);
  DATAMUNGE_TRY(s);
  datamunge_plot_PlotSettings* st = datamunge_plot_settings(p);
  datamunge_plot_PlotSettings_set_size(st, 850, 850);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_margins(st, 95, 35, 60, 70));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(st, cx - half, cx + half));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(st, cy - half, cy + half));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("x")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("y")));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Actual rigid alignment: xy projection"));
}
