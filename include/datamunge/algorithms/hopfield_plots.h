/** @file hopfield_plots.h
 *  @brief Hopfield network graphics in C: the weight matrix as a diverging heatmap, the energy
 *         after every single-unit decision of a recall trace, and its plot.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages, plot verb
 *  and colour-scale errors, DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/algorithms/hopfield_plots.hpp (plot_weight_matrix(), EnergyPath,
 *  hopfield_update_energies(), plot_recall_energy()) wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_HOPFIELD_PLOTS_H
#define DATAMUNGE_ALGORITHMS_HOPFIELD_PLOTS_H

#include <datamunge/algorithms/hopfield_network.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Draws a square weight matrix as a heatmap on a diverging scale symmetric about zero,
 *         with a subtitle on its range, sign balance and symmetry (plot_weight_matrix()).
 *  @param p The plot to write into (normally an empty plot).
 *  @param weights One row view per unit.  @param n Number of rows.
 *  @param title Plot title.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_weight_matrix: empty matrix",
 *          "plot_weight_matrix: matrix must be square", colour-scale and heatmap errors),
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_plot_weight_matrix(datamunge_plot_PlotBuilder* p,
                                                                        const datamunge_cvec_f64* weights, size_t n,
                                                                        datamunge_text title);

/** @brief Energy after each decision of a recall (C++ `EnergyPath`, library-allocated). Release
 *         with datamunge_algorithms_EnergyPath_free(). */
typedef struct datamunge_algorithms_EnergyPath {
  double* energy;      /**< Energy before the first decision, then after each decision. */
  size_t energy_size;  /**< Number of energies (decisions + 1). */
  size_t* flips;       /**< 1-based decision numbers at which a unit changed sign. */
  size_t flips_size;   /**< Number of flips. */
  size_t sweep_length; /**< Decisions per sweep (the number of units), 0 if unknown. */
} datamunge_algorithms_EnergyPath;

/** @brief Releases the arrays of @p path and zeroes it (NULL is accepted). */
DATAMUNGE_C_API void datamunge_algorithms_EnergyPath_free(datamunge_algorithms_EnergyPath* path);

/** @brief Replays the energy of a recall decision by decision: deciding unit i with local field
 *         h_i changes the energy by -(after - before) h_i (hopfield_update_energies()).
 *  @param sweep_length Number of units (the length of the initial state).
 *  @param initial_energy Energy of the initial state.
 *  @param updates Every decision in order, sweep after sweep.
 *  @param n_updates Number of decisions.
 *  @param out Receives the path (zeroed first).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopfield_update_energies(
    size_t sweep_length, double initial_energy, const datamunge_algorithms_HopfieldUpdate* updates, size_t n_updates,
    datamunge_algorithms_EnergyPath* out);

/** @brief Energy against decision number, with flips marked and sweep boundaries in grey
 *         (plot_recall_energy()).
 *  @param p The plot to write into (normally an empty plot).
 *  @param energy The energies.  @param n Their number.
 *  @param flips 1-based decision numbers of the flips.  @param n_flips Their number.
 *  @param sweep_length Decisions per sweep (0 for no sweep lines).
 *  @param title Plot title.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_recall_energy: empty energy path",
 *          "plot_recall_energy: flip index out of range", verb errors), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_plot_recall_energy(datamunge_plot_PlotBuilder* p,
                                                                        const double* energy, size_t n,
                                                                        const size_t* flips, size_t n_flips,
                                                                        size_t sweep_length, datamunge_text title);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HOPFIELD_PLOTS_H */
