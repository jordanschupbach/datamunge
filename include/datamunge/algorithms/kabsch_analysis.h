/** @file kabsch_analysis.h
 *  @brief Six-point rigid-alignment fixture (source and rotated, shifted, perturbed target) and
 *         an equal-scale xy projection plot written into a plot builder.
 *
 *  Point sets are flat arrays of xyz triples. C++: datamunge/algorithms/kabsch_analysis.hpp
 *  wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_KABSCH_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_KABSCH_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Number of points of the demo clouds. */
#define DATAMUNGE_ALGORITHMS_KABSCH_DEMO_POINTS 6

/** @brief Copies the six-point demo source cloud.
 *  @param out Receives 3 * DATAMUNGE_ALGORITHMS_KABSCH_DEMO_POINTS coordinates (xyz triples). */
DATAMUNGE_C_API void datamunge_algorithms_kabsch_demo_source(double* out);

/** @brief The demo source rotated 40 degrees about (1, 1, 1)/sqrt(3) (Rodrigues), shifted by
 *         (5, -2, 1) and perturbed by -/+@p amplitude alternately (even points -, odd +; x and z
 *         get +n, y gets -n).
 *  @param amplitude Finite non-negative perturbation.
 *  @param out Receives 3 * DATAMUNGE_ALGORITHMS_KABSCH_DEMO_POINTS coordinates.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Kabsch fixture amplitude");
 *          DATAMUNGE_OVERFLOW ("Kabsch fixture overflow") for a nonfinite coordinate. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_kabsch_demo_target(double amplitude, double* out);

/** @brief Draws the xy projections of source, target and aligned points on equal scales
 *         (850 x 850 px, margins (95, 35, 60, 70), square limits 0.65 x span around the centre).
 *  @param p Builder (normally an empty plot).
 *  @param source xyz triples.  @param n_source Their number.
 *  @param target xyz triples.  @param n_target Their number.
 *  @param aligned xyz triples.  @param n_aligned Their number.
 *  @param max_pairs Display ceiling on @p n_source; 0 disables it.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Kabsch complete display ceiling");
 *          DATAMUNGE_INVALID_ARGUMENT ("Kabsch display shape", "Kabsch nonfinite display",
 *          "Kabsch display span", "Kabsch padded display span"); DATAMUNGE_NO_MEMORY; or a
 *          plot verb error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_kabsch_xy_plot(datamunge_plot_PlotBuilder* p,
                                                                     const double* source, size_t n_source,
                                                                     const double* target, size_t n_target,
                                                                     const double* aligned, size_t n_aligned,
                                                                     size_t max_pairs);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_KABSCH_ANALYSIS_H */
