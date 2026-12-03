/** @file boxed_search_detail.c
 *  @brief Shared box validation, scaling and checked scoring (boxed_search_detail.h). */
#include "boxed_search_detail.h"

#include <math.h>

datamunge_status datamunge_optim_detail_validate_box(
    size_t        dimension,
    const double* lower,
    size_t        lower_size,
    const double* upper,
    size_t        upper_size,
    size_t        budget) {
  size_t axis;
  if (dimension == 0 || lower_size != dimension || upper_size != dimension || budget == 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "Boxed search requires a nonempty box and positive budget");
  for (axis = 0; axis < dimension; ++axis)
    if (!isfinite(lower[axis]) || !isfinite(upper[axis]) || lower[axis] > upper[axis])
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "Boxed search requires finite ordered bounds");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_detail_normalize_start(
    double*       start,
    size_t        n,
    const double* lower,
    const double* upper,
    double*       unit) {
  size_t axis;
  for (axis = 0; axis < n; ++axis) {
    double width;
    if (!isfinite(start[axis]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Boxed search requires a finite start");
    /* std::clamp(start, lower, upper) as std::min(std::max(start, lower), upper) */
    start[axis] = start[axis] < lower[axis] ? lower[axis] : start[axis];
    start[axis] = upper[axis] < start[axis] ? upper[axis] : start[axis];
    width       = upper[axis] - lower[axis];
    if (isinf(width)) {
      /* Halve both differences before subtraction to normalize very wide boxes. */
      unit[axis] = (start[axis] / 2 - lower[axis] / 2) / (upper[axis] / 2 - lower[axis] / 2);
    } else if (width > 0) {
      unit[axis] = (start[axis] - lower[axis]) / width;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_detail_score(
    const datamunge_optim_ArbitraryFunction* function,
    const double*                            point,
    size_t                                   n,
    double*                                  value) {
  double v = 0.0;
  DATAMUNGE_TRY(function->evaluate(function->self, point, n, &v));
  if (!isfinite(v))
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Boxed search requires finite objective values");
  *value = v;
  return DATAMUNGE_OK;
}
