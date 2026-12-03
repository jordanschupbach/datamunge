/** @file boxed_search_detail.h
 *  @brief Private: validation, unit-box scaling and checked scoring shared by the boxed
 *         optimizers (CMA-ES, random search, annealing search, ...).
 *
 *  C++: boxed_search_detail.hpp (datamunge::optim::detail) wraps this API. Not installed;
 *  include with a path relative to src/datamunge/optim/.
 */
#ifndef DATAMUNGE_OPTIM_BOXED_SEARCH_DETAIL_H
#define DATAMUNGE_OPTIM_BOXED_SEARCH_DETAIL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Checks the dimension, the bounds and the work budget.
 *  @param dimension Coordinate count.  @param lower Lower bounds.  @param lower_size Their count.
 *  @param upper Upper bounds.  @param upper_size Their count.  @param budget Objective-call budget.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("Boxed search requires a nonempty box and
 *          positive budget", "Boxed search requires finite ordered bounds"). */
datamunge_status datamunge_optim_detail_validate_box(
    size_t        dimension,
    const double* lower,
    size_t        lower_size,
    const double* upper,
    size_t        upper_size,
    size_t        budget);

/** @brief Clamps @p start into the box (in place) and writes it in unit-box coordinates.
 *
 *  Axes are processed in order; a nonfinite coordinate stops with earlier axes already clamped.
 *  @param start n coordinates, clamped in place.  @param n Their count.  @param lower Valid lower
 *         bounds (n).  @param upper Valid upper bounds (n).  @param unit Receives n unit-box
 *         coordinates (0 on fixed axes; caller buffer, zero-filled by the caller).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("Boxed search requires a finite start"). */
datamunge_status datamunge_optim_detail_normalize_start(
    double*       start,
    size_t        n,
    const double* lower,
    const double* upper,
    double*       unit);

/** @brief Evaluates @p point and requires a finite value.
 *  @param function Objective.  @param point Trial.  @param n Its size.  @param value Receives it.
 *  @return DATAMUNGE_OK, the callback's status or DATAMUNGE_DOMAIN_ERROR ("Boxed search
 *          requires finite objective values"). */
datamunge_status datamunge_optim_detail_score(
    const datamunge_optim_ArbitraryFunction* function,
    const double*                            point,
    size_t                                   n,
    double*                                  value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_BOXED_SEARCH_DETAIL_H */
