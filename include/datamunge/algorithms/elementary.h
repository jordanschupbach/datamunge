/** @file elementary.h
 *  @brief Alpha max plus beta min magnitude estimates: coefficient choices, exact error range
 *         and the polygon (multi-line) refinement.
 *
 *  C++: datamunge/algorithms/elementary.hpp wraps this API (alpha_max_beta_min and friends).
 *  Kahan summation, Newton division and roots live in kahan.h, newton_division.h and nth_root.h.
 */
#ifndef DATAMUNGE_ALGORITHMS_ELEMENTARY_H
#define DATAMUNGE_ALGORITHMS_ELEMENTARY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Weights of alpha * max(|x|, |y|) + beta * min(|x|, |y|). */
typedef struct datamunge_algorithms_AlphaBetaCoefficients {
  double alpha; /**< Weight on the larger absolute component. */
  double beta;  /**< Weight on the smaller absolute component. */
} datamunge_algorithms_AlphaBetaCoefficients;

/** @brief Range of estimate / |v| over all directions. */
typedef struct datamunge_algorithms_AlphaBetaErrorRange {
  double min_ratio;  /**< Smallest ratio. */
  double max_ratio;  /**< Largest ratio. */
  double peak_error; /**< max(|min_ratio - 1|, |max_ratio - 1|). */
} datamunge_algorithms_AlphaBetaErrorRange;

/** @brief Estimate with the minimax coefficients.
 *  @param x First component.  @param y Second component.  @return The estimate of hypot(x, y). */
DATAMUNGE_C_API double datamunge_algorithms_alpha_max_beta_min(double x, double y);

/** @brief Estimate with the given coefficients.
 *  @param x First component.  @param y Second component.  @param coefficients The weights.
 *  @return alpha * max + beta * min. */
DATAMUNGE_C_API double datamunge_algorithms_alpha_max_beta_min_with_coefficients(
    double x, double y, datamunge_algorithms_AlphaBetaCoefficients coefficients);

/** @brief Coefficients with equal over- and underestimate (peak error about 3.96%).
 *  @return The coefficients. */
DATAMUNGE_C_API datamunge_algorithms_AlphaBetaCoefficients datamunge_algorithms_alpha_max_beta_min_minimax(void);

/** @brief alpha = 1, beta = tan(pi/8): never underestimates.
 *  @return The coefficients. */
DATAMUNGE_C_API datamunge_algorithms_AlphaBetaCoefficients
datamunge_algorithms_alpha_max_beta_min_no_underestimate(void);

/** @brief Least-squares coefficients over the first octant.
 *  @return The coefficients. */
DATAMUNGE_C_API datamunge_algorithms_AlphaBetaCoefficients
datamunge_algorithms_alpha_max_beta_min_least_squares(void);

/** @brief Exact ratio range of the estimate over all directions.
 *  @param coefficients The weights.  @return The range. */
DATAMUNGE_C_API datamunge_algorithms_AlphaBetaErrorRange
datamunge_algorithms_alpha_max_beta_min_error(datamunge_algorithms_AlphaBetaCoefficients coefficients);

/** @brief Minimax coefficients for @p lines equal sectors of the first octant.
 *  @param lines Number of lines (>= 1).  @param out Receives them (capacity lines).
 *  @return DATAMUNGE_INVALID_ARGUMENT if lines < 1. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_alpha_max_beta_min_polygon(
    int lines, datamunge_algorithms_AlphaBetaCoefficients* out);

/** @brief Largest estimate over several lines.
 *  @param x First component.  @param y Second component.
 *  @param lines The lines.  @param count Their number.  @param out Receives the estimate.
 *  @return DATAMUNGE_INVALID_ARGUMENT if count is zero. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_alpha_max_beta_min_lines(
    double x, double y, const datamunge_algorithms_AlphaBetaCoefficients* lines, size_t count, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ELEMENTARY_H */
