/** @file curve.c
 *  @brief Samples a callback and draws its line through the native plot builder.
 */
#include <datamunge/plot/curve.h>

#include <datamunge/base/alloc.h>

#include <stdint.h>

/** @brief Validates the common sampling parameters before allocation or callback invocation. */
static datamunge_status validate(datamunge_plot_CurveFn fn, double from, double to, size_t count) {
  if (count < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::curve: n must be at least 2");
  if (!(to > from)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::curve: require to > from");
  if (!fn) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::curve: missing callback");
  return DATAMUNGE_OK;
}

/** @brief Fills the abscissas and ordinates after validation. */
static datamunge_status sample(datamunge_plot_CurveFn fn, void* user,
    double from, double to, size_t count, double* x, double* y) {
  for (size_t i = 0; i < count; ++i) {
    const double at = from + (to - from) * (double)i / (double)(count - 1);
    x[i] = at;
    DATAMUNGE_TRY(fn(at, user, &y[i]));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_curve_samples(datamunge_plot_CurveFn fn, void* user,
    double from, double to, size_t count, double* x, double* y) {
  DATAMUNGE_TRY(validate(fn, from, to, count));
  if (!x || !y) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::curve: missing output");
  return sample(fn, user, from, to, count, x, y);
}

datamunge_status datamunge_plot_curve(datamunge_plot_PlotBuilder* plot, datamunge_plot_CurveFn fn,
    void* user, double from, double to, size_t count, datamunge_text label, datamunge_plot_RGB color) {
  DATAMUNGE_TRY(validate(fn, from, to, count));
  if (!plot) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::curve: missing plot");
  if (count > SIZE_MAX / sizeof(double) / 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RPlot::curve: too many samples");
  double* x = datamunge_alloc(2 * count * sizeof(*x));
  if (!x) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate curve samples");
  double* y = x + count;
  datamunge_status status = sample(fn, user, from, to, count, x, y);
  if (status == DATAMUNGE_OK) status = datamunge_plot_line(plot, x, count, y, count, label, color, 2.0);
  datamunge_free(x);
  return status;
}
