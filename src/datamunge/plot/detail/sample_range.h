/** @file sample_range.h
 *  @brief Ordered extrema of borrowed plot samples.
 */
#ifndef DATAMUNGE_PLOT_SAMPLE_RANGE_H
#define DATAMUNGE_PLOT_SAMPLE_RANGE_H

#include <datamunge/base/view.h>

/** @brief Finds the first minimum and the last maximum in a nonempty sample vector.
 *  Evaluates adjacent pairs in the same order as the legacy minmax_element traversal.
 */
static inline void datamunge_plot_sample_range(datamunge_cvec_f64 v, double range[2]) {
  range[0] = range[1] = datamunge_cvec_f64_get(v, 0);
  size_t i = 1;
  if (v.size > 1) {
    const double value = datamunge_cvec_f64_get(v, i++);
    if (value < range[0]) range[0] = value;
    else range[1] = value;
  }
  while (i + 1 < v.size) {
    const double a = datamunge_cvec_f64_get(v, i++);
    const double b = datamunge_cvec_f64_get(v, i++);
    const int reverse = b < a;
    const double low = reverse ? b : a, high = reverse ? a : b;
    if (low < range[0]) range[0] = low;
    if (!(high < range[1])) range[1] = high;
  }
  if (i < v.size) {
    const double value = datamunge_cvec_f64_get(v, i);
    if (value < range[0]) range[0] = value;
    else if (!(value < range[1])) range[1] = value;
  }
}
#endif
